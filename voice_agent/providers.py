"""Provider factories for STT / LLM / TTS.

The rest of the codebase never imports a provider plugin directly. Swapping a
provider is a change to the environment, not to agent code.

Per-provider notes that are NOT interchangeable:
  * Deepgram Flux (STTv2) does its own end-of-turn modelling and accepts live
    keyterm updates. Nova-3 does not.
  * ElevenLabs needs enable_ssml_parsing=True before it honours <break> tags, and
    it is not markup-capable for the SDK's expressive mode.
  * LiveKit Inference TTS is the only route to expressive mode today.
"""

from __future__ import annotations

import logging

from livekit.agents import inference, llm as llm_api, stt as stt_api, tts as tts_api
from livekit.plugins import cartesia, deepgram, elevenlabs, openai, silero

from .config import ProviderConfig, RealismConfig, Settings

logger = logging.getLogger("voice_agent.providers")

# LiveKit Inference model prefixes whose markup dialect the SDK can teach an LLM.
# These are the real model-string spellings: Inworld's is "inworld/inworld-tts-2",
# not "inworld/tts-2", and only tts-2 onwards supports markup (tts-1 does not).
MARKUP_CAPABLE_PREFIXES = (
    "cartesia/",
    "inworld/inworld-tts-2",
    "xai/",
    "fishaudio/",
    "gemini/",
)

# Direct plugins that declare a markup dialect of their own (they override
# TTS.markup._provider_key). Cartesia does; ElevenLabs does not.
MARKUP_CAPABLE_PLUGINS = ("cartesia",)


def build_stt(cfg: ProviderConfig) -> stt_api.STT:
    """Streaming STT. Flux is preferred: it models end-of-turn from audio."""
    if cfg.stt == "deepgram_flux":
        primary: stt_api.STT = deepgram.STTv2(
            model=cfg.stt_model,
            # Eager end-of-turn lets the pipeline start work on a provisional
            # transcript instead of waiting for the finalised one. This is the
            # cheapest reduction of the gap the caller feels after they stop.
            eager_eot_threshold=cfg.flux_eager_eot_threshold,
            eot_threshold=cfg.flux_eot_threshold,
            eot_timeout_ms=cfg.flux_eot_timeout_ms,
        )
    elif cfg.stt == "deepgram_nova":
        primary = deepgram.STT(
            model=cfg.stt_model if cfg.stt_model.startswith("nova") else "nova-3",
            # Keep fillers in the transcript: the LLM reads them as cues that the
            # caller is hesitating, and they make summaries more faithful.
            filler_words=True,
            interim_results=True,
            no_delay=True,
        )
    else:
        primary = inference.STT(model=cfg.inference_stt_model)

    if cfg.enable_fallback and cfg.fallback_stt_model:
        return stt_api.FallbackAdapter(
            [primary, inference.STT(model=cfg.fallback_stt_model)]
        )
    return primary


def build_llm(cfg: ProviderConfig) -> llm_api.LLM:
    if cfg.llm == "openai":
        primary: llm_api.LLM = openai.LLM(
            model=cfg.llm_model,
            # A stable cache key lets the provider reuse the cached prefix of our
            # system prompt across turns and calls. The realism instructions are
            # long and identical every turn, so this is a direct cut to
            # time-to-first-token, which the measurements show is a large share
            # of the gap the caller feels.
            prompt_cache_key=cfg.prompt_cache_key or None,
            **(
                {"max_completion_tokens": cfg.max_completion_tokens}
                if cfg.max_completion_tokens > 0
                else {}
            ),
        )
    else:
        primary = inference.LLM(model=cfg.inference_llm_model)

    if cfg.enable_fallback and cfg.fallback_llm_model:
        return llm_api.FallbackAdapter(
            [primary, inference.LLM(model=cfg.fallback_llm_model)]
        )
    return primary


def build_tts(cfg: ProviderConfig, realism: RealismConfig) -> tts_api.TTS:
    if cfg.tts == "cartesia":
        kwargs: dict = {"model": cfg.tts_model}
        if cfg.tts_voice:
            kwargs["voice"] = cfg.tts_voice
        if cfg.tts_speed:
            kwargs["speed"] = cfg.tts_speed
        primary: tts_api.TTS = cartesia.TTS(
            # Cartesia is markup-capable, so expressive mode drives emotion
            # inline. We deliberately do NOT set a static `emotion` here: a fixed
            # emotion fights the per-sentence markup the LLM emits.
            **kwargs,
        )
    elif cfg.tts == "elevenlabs":
        kwargs = {"model": cfg.tts_model}
        if cfg.tts_voice:
            kwargs["voice_id"] = cfg.tts_voice
        primary = elevenlabs.TTS(
            # Without this, <break time="300ms"/> is read aloud as literal text.
            enable_ssml_parsing=realism.ssml_breaks,
            # auto_mode cuts first-byte latency by removing input buffering.
            auto_mode=True,
            **kwargs,
        )
    else:
        primary = inference.TTS(model=cfg.inference_tts_model)

    if cfg.enable_fallback and cfg.fallback_tts_model:
        return tts_api.FallbackAdapter(
            [primary, inference.TTS(model=cfg.fallback_tts_model)]
        )
    return primary


def build_vad(prewarmed: object | None = None):
    """Silero VAD. Always prewarm in the server setup_fnc; loading costs ~1s.

    min_silence_duration is left at the default because the turn detector, not VAD,
    decides the turn. Shortening it here only makes barge-in jumpier.
    """
    if prewarmed is not None:
        return prewarmed
    return silero.VAD.load()


def expressive_is_effective(cfg: ProviderConfig, realism: RealismConfig) -> bool:
    """Whether expressive mode will actually do anything with this TTS.

    Returning False lets the caller log a warning and use the SSML prompt path
    instead of shipping a demo that silently has no expressive markup at all.
    """
    if not realism.expressive:
        return False
    if cfg.tts == "inference":
        return cfg.inference_tts_model.startswith(MARKUP_CAPABLE_PREFIXES)
    return cfg.tts in MARKUP_CAPABLE_PLUGINS


def markup_profile(tts: tts_api.TTS, *, expressive_on: bool) -> tuple[str, bool]:
    """Ask the TTS what it can actually do, and derive the prompt settings.

    Returns (pause_markup_mode, supports_nonverbals).

    This is queried off the instance rather than inferred from config because the
    capability matrix is per-provider and not obvious. Cartesia, for instance, is
    markup-capable but its guide states it has no non-verbal sounds and teaches no
    disfluencies at all - so telling the model to laugh would produce either
    stripped tags or literal text read aloud.
    """
    provider_key = ""
    nonverbals: dict = {}
    try:
        provider_key = tts.markup._provider_key()
        nonverbals = tts.markup.info.nonverbals or {}
    except Exception:  # pragma: no cover - older/!markup plugins
        pass

    if expressive_on and provider_key:
        # The SDK teaches one universal `<expr/>` dialect and lowers it to the
        # provider's native syntax, so expr is correct for every markup provider.
        return "expr", bool(nonverbals)

    # No markup layer: raw SSML, which only helps if the plugin parses it.
    return "ssml", False


def describe(settings: Settings) -> str:
    """One-line pipeline summary for the startup log."""
    p = settings.providers
    stt = p.inference_stt_model if p.stt == "inference" else f"{p.stt}:{p.stt_model}"
    llm_ = p.inference_llm_model if p.llm == "inference" else f"{p.llm}:{p.llm_model}"
    tts = p.inference_tts_model if p.tts == "inference" else f"{p.tts}:{p.tts_model}"
    mode = (
        "expressive(native markup)"
        if expressive_is_effective(p, settings.realism)
        else "ssml-prompt"
    )
    return (
        f"stt={stt} llm={llm_} tts={tts} "
        f"turn_detector={settings.turns.detector_version} realism={mode}"
    )
