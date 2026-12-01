"""Agent entrypoint.

Run it:
    uv run python -m voice_agent.agent download-files   # once, fetches the VAD model
    uv run python -m voice_agent.agent console          # talk to it in the terminal
    uv run python -m voice_agent.agent dev              # connect to a LiveKit room

`console` needs no LiveKit account as long as TURN_DETECTOR_VERSION=v1-mini, since
the local detector runs on CPU. `dev` needs LiveKit credentials.
"""

from __future__ import annotations

import json
import logging
import os
import sys

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, cli
from livekit.agents import room_io

from . import disfluency, observability, providers, reporting, turn_config
from .config import settings
from .prompts.recruiter import ScreeningBrief, build_instructions, greeting
from .tools.screening import SCREENING_TOOLS, SessionData

logger = logging.getLogger("voice_agent")

server = AgentServer()


def _prewarm(proc: JobProcess) -> None:
    """Load the VAD model once per process rather than once per call.

    Loading Silero costs around a second. Paying that on the first call of each
    worker process shows up directly as a slow greeting.
    """
    proc.userdata["vad"] = providers.build_vad()
    logger.info("prewarmed vad")


server.setup_fnc = _prewarm


def _brief_from_job(ctx: JobContext) -> tuple[ScreeningBrief, str | None]:
    """Build the screening brief for this call.

    Job metadata wins, then room metadata, then environment, then the built-in
    demo default. In the full platform this is a database lookup keyed by
    tenant/business/agent - the shape is the same, which is why nothing here is
    hardcoded into the agent.

    Room metadata is read as well as job metadata because an agent registered
    without an explicit `agent_name` is dispatched automatically and therefore
    receives no job metadata; the room is then the only place a caller-specific
    brief can travel. The demo UI uses that path.
    """
    brief = ScreeningBrief()
    candidate_name: str | None = os.getenv("CANDIDATE_NAME") or None

    # Env overrides for quick demo tweaks without editing code.
    for env_key, attr in (
        ("COMPANY_NAME", "company_name"),
        ("JOB_ROLE", "job_role"),
        ("JOB_LOCATION", "job_location"),
    ):
        if os.getenv(env_key):
            setattr(brief, attr, os.getenv(env_key))

    sources: list[str] = []
    # ctx.job.room, not ctx.room: the room object is not populated until the
    # agent connects, which happens after this runs, so reading ctx.room here
    # silently yields nothing. The job's room info carries the metadata the room
    # was created with.
    try:
        room_meta = (ctx.job.room.metadata or "").strip()
    except Exception:
        room_meta = ""
    if room_meta:
        sources.append(room_meta)
    job_meta = (ctx.job.metadata or "").strip()
    if job_meta:
        sources.append(job_meta)  # job metadata is applied last, so it wins

    for raw in sources:
        try:
            meta = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("call metadata is not valid json; ignoring it")
            continue
        if isinstance(meta, dict):
            candidate_name = meta.get("candidate_name") or candidate_name
            for key, value in (meta.get("brief") or {}).items():
                if hasattr(brief, key):
                    setattr(brief, key, value)

    return brief, candidate_name


class RecruitmentAgent(Agent):
    """Alex. Behaviour is in the instructions; tools do the side effects.

    Disfluency rate and placement are NOT left to the prompt - see
    voice_agent/disfluency.py for the evidence on why that does not work. They are
    injected deterministically on the way to the synthesiser.
    """

    def __init__(
        self, brief: ScreeningBrief, *, pause_markup: str, nonverbal: bool
    ) -> None:
        super().__init__(
            instructions=build_instructions(
                brief,
                pause_markup=pause_markup,
                nonverbal=nonverbal,
            ),
            tools=list(SCREENING_TOOLS),
        )
        self._disfluency = disfluency.config_from_env(os.getenv)

    async def tts_node(self, text, model_settings):  # noqa: ANN001, ANN201
        """Inject disfluencies between the LLM and the voice.

        This runs after the chat context is written, so the model is never
        conditioned on its own injected hesitations and the logged transcript
        stays clean. Only the audio differs.
        """
        # Always run the transform, even with injection disabled: it also strips
        # punctuation the synthesiser would pronounce ("..." -> "dot dot dot"),
        # which comes from the model's own output rather than from injection.
        injector = disfluency.DisfluencyInjector(self._disfluency)

        async def _transformed():
            # Keep a copy of exactly what the synthesiser received. The chat
            # transcript is NOT this text - it is pre-injection and
            # pre-sanitisation - so without this there is no way to tell which
            # characters caused a mispronunciation. Logged with repr() so
            # invisible and non-ASCII characters are identifiable.
            spoken: list[str] = []
            async for chunk in text:
                out = injector.feed(chunk)
                if out:
                    spoken.append(out)
                    yield out
            # The last word is held back until the stream ends, so it must be
            # released or the final word of every turn would be dropped.
            tail = injector.flush()
            if tail:
                spoken.append(tail)
                yield tail
            logger.info(
                "tts text (%d injected): %r",
                injector.injected_count,
                "".join(spoken),
            )

        return Agent.default.tts_node(self, _transformed(), model_settings)


@server.rtc_session(agent_name=settings.agent_name)
async def entrypoint(ctx: JobContext) -> None:
    brief, candidate_name = _brief_from_job(ctx)
    call_id = ctx.room.name or "console"

    expressive_on = providers.expressive_is_effective(settings.providers, settings.realism)
    if settings.realism.expressive and not expressive_on:
        # Fail loudly rather than shipping a demo that silently has no markup.
        logger.warning(
            "EXPRESSIVE=true but TTS %r is not markup-capable; using SSML prompt path "
            "instead. Set TTS_PROVIDER=inference with a cartesia/inworld-tts-2/xai/"
            "fishaudio/gemini model to enable native expressive mode.",
            settings.providers.tts_model or settings.providers.inference_tts_model,
        )

    # Build the TTS first: what it can actually do decides how the model is told
    # to speak. Asking the instance beats inferring from config, because the
    # capability matrix is per-provider and surprising.
    tts = providers.build_tts(settings.providers, settings.realism)
    pause_markup, tts_nonverbals = providers.markup_profile(
        tts, expressive_on=expressive_on
    )
    nonverbal = settings.realism.nonverbal_sounds and tts_nonverbals
    if settings.realism.nonverbal_sounds and not tts_nonverbals:
        logger.warning(
            "NONVERBAL_SOUNDS=true but this TTS reports no non-verbal sounds; "
            "laughter/breath guidance is being left out of the prompt so the model "
            "does not emit tags that get stripped. Switch to TTS_PROVIDER=inference "
            "with inworld/tts-2, fishaudio or xai to get real laughs and breaths."
        )

    session = AgentSession(
        stt=providers.build_stt(settings.providers),
        llm=providers.build_llm(settings.providers),
        tts=tts,
        vad=ctx.proc.userdata.get("vad") or providers.build_vad(),
        turn_handling=turn_config.build_turn_handling(settings.turns),
        # Native markup steering when the provider supports it. Note this does NOT
        # replace the realism prompt: the SDK's guide covers markup vocabulary,
        # not conversational behaviour, and some providers teach no disfluencies.
        expressive=turn_config.build_expressive(settings.realism) if expressive_on else False,
        # Feed the candidate's and company's names to STT as keyterms so they are
        # not mangled - names are the most common transcription failure on these
        # calls, and a mangled name in turn one wrecks the whole call.
        stt_context_options=_stt_context(brief, candidate_name),
        userdata=SessionData(brief=brief, call_id=call_id),
        max_tool_steps=settings.max_tool_steps,
    )

    tracker = observability.attach(session, call_id=call_id)

    data: SessionData = session.userdata

    @session.on("conversation_item_added")
    def _record_turn(ev) -> None:  # noqa: ANN001 - SDK event type
        """Keep a plain-text transcript on the session record.

        Separate from observability's logging: that writes to the log, this is
        state a UI can read. Reads text_content so tool calls and audio-only
        items are skipped rather than appearing as empty turns.
        """
        text = (getattr(ev.item, "text_content", None) or "").strip()
        role = getattr(ev.item, "role", "")
        if not text or role not in ("user", "assistant"):
            return
        data.transcript.append({"role": role, "text": text})
        reporting.publish(data)

    await session.start(
        RecruitmentAgent(brief, pause_markup=pause_markup, nonverbal=nonverbal),
        room=ctx.room,
        room_input_options=room_io.RoomInputOptions(
            # Telephony audio is narrowband and noisy; without this the VAD and STT
            # both degrade on real calls.
            noise_cancellation=_noise_cancellation(),
        ),
    )

    logger.info(
        "session started | %s | call_id=%s",
        providers.describe(settings),
        call_id,
    )

    # Outbound: we called them, so we speak first. For inbound, waiting for the
    # caller to speak first is the natural order.
    if os.getenv("CALL_DIRECTION", "outbound").lower() == "outbound":
        # Wait for a human to actually be in the room before greeting. Greeting an
        # empty room wastes the opening line, and racing the first inbound audio
        # against preemptive generation can produce two greetings back to back.
        try:
            await ctx.wait_for_participant()
        except Exception:  # console mode has no remote participant
            pass
        await session.generate_reply(instructions=greeting(brief, candidate_name))

    async def _log_summary() -> None:
        logger.info(
            "latency summary %s",
            tracker.summary(),
            extra={"call_id": call_id},
        )
        # The candidate record only exists in memory, so a call that ends by the
        # caller hanging up (rather than through end_call) would otherwise be
        # lost. Publishing here covers every exit path.
        if data.ended_reason is None:
            data.ended_reason = "disconnected"
        await reporting.publish_now(data, final=True)

    ctx.add_shutdown_callback(_log_summary)


def _stt_context(brief: ScreeningBrief, candidate_name: str | None):
    """Keyterms for STT, plus automatic extraction of new ones as the call goes.

    Deepgram Flux accepts keyterm updates mid-stream, so terms the candidate
    introduces (their employer, a framework) can be added without reconnecting.
    """
    from livekit.agents import KeytermDetectionOptions, STTContextOptions

    terms = [brief.company_name, brief.job_role, brief.recruiter_name]
    if candidate_name:
        terms.append(candidate_name)
    terms.extend(brief.must_haves)

    return STTContextOptions(
        keyterms=[t for t in terms if t],
        keyterm_detection=KeytermDetectionOptions(enabled=True, turn_interval=3),
    )


def _noise_cancellation():
    """Background voice cancellation.

    BVCTelephony is tuned for narrowband phone audio and is the right choice for
    SIP calls; plain BVC is for wideband web audio. Using the wrong one measurably
    hurts STT accuracy, so it is a separate setting rather than inferred.
    """
    mode = os.getenv("NOISE_CANCELLATION_MODE", "bvc" if settings.noise_cancellation else "off")
    mode = mode.strip().lower()
    if mode in ("off", "none", ""):
        return None
    try:
        from livekit.plugins import noise_cancellation

        if mode in ("bvc_telephony", "telephony"):
            return noise_cancellation.BVCTelephony()
        if mode == "nc":
            return noise_cancellation.NC()
        return noise_cancellation.BVC()
    except Exception as exc:  # pragma: no cover - plugin/credential dependent
        logger.warning("noise cancellation unavailable (%s); continuing without", exc)
        return None


def main() -> None:
    # Force UTF-8 on the log stream. The default Windows code page replaces
    # em dashes and ellipses with U+FFFD, which made it impossible to tell from
    # the log which character the voice was mispronouncing.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )

    # Refuse to look operational without the credentials the chosen providers need.
    # download-files and the help output do not need keys, so they are exempt.
    argv = sys.argv[1:]
    exempt = not argv or argv[0] in {"download-files", "--help", "-h"}
    missing = settings.missing_credentials()
    if missing and not exempt:
        print(
            "Missing required credentials for the selected providers:\n"
            + "\n".join(f"  - {key}" for key in missing)
            + "\n\nSet them in .env (see .env.example). Nothing was started.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    cli.run_app(server)


if __name__ == "__main__":
    main()
