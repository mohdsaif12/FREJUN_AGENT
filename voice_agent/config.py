"""Central configuration. Every latency- and realism-sensitive knob lives here.

Nothing in this file is hardcoded to a tenant or a business; values come from the
environment so the same image can run any agent. Provider selection is a string so
providers can be swapped without touching agent code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

STTProvider = Literal["deepgram_flux", "deepgram_nova", "inference"]
LLMProvider = Literal["openai", "inference"]
TTSProvider = Literal["cartesia", "elevenlabs", "inference"]


def _b(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class ProviderConfig:
    """Which provider backs each stage of the pipeline."""

    stt: STTProvider = os.getenv("STT_PROVIDER", "deepgram_flux")  # type: ignore[assignment]
    llm: LLMProvider = os.getenv("LLM_PROVIDER", "openai")  # type: ignore[assignment]
    tts: TTSProvider = os.getenv("TTS_PROVIDER", "cartesia")  # type: ignore[assignment]

    # Model identifiers, overridable so we never pin a version in code.
    stt_model: str = os.getenv("STT_MODEL", "flux-general-en")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4.1-mini")
    tts_model: str = os.getenv("TTS_MODEL", "sonic-3")
    tts_voice: str = os.getenv("TTS_VOICE", "")
    # Speaking rate. For Cartesia sonic-3 this is a MULTIPLIER and the model
    # rejects anything outside 0.6-2.0 (the older -1.0..1.0 scale does not
    # apply, and an out-of-range value is refused with a warning and ignored).
    # 1.0 is neutral; its neutral read as too fast on a phone call.
    tts_speed: float = _f("TTS_SPEED", 0.9)

    # LiveKit Inference model strings, used when a stage is set to "inference".
    inference_stt_model: str = os.getenv("INFERENCE_STT_MODEL", "deepgram/nova-3")
    inference_llm_model: str = os.getenv("INFERENCE_LLM_MODEL", "openai/gpt-4.1-mini")
    inference_tts_model: str = os.getenv(
        "INFERENCE_TTS_MODEL", "inworld/tts-2:Ashley"
    )

    # Hard ceiling on reply length. 0 leaves it unset. A cap guarantees short
    # turns but can cut a sentence mid-word, so the prompt is the primary
    # control and this is only a backstop against runaway monologues.
    max_completion_tokens: int = _i("MAX_COMPLETION_TOKENS", 0)

    # Stable key so the provider can reuse the cached prompt prefix across turns
    # and calls. Change it when the system prompt changes materially.
    prompt_cache_key: str = os.getenv("PROMPT_CACHE_KEY", "taskshift-recruiter-v1")

    # Deepgram Flux end-of-turn tuning. Flux models turn ends itself, and these
    # thresholds decide how quickly it finalises a transcript, which is the first
    # leg of the pause the caller feels after they stop talking.
    #   eot_threshold       lower = commits the turn sooner (more false cutoffs)
    #   eager_eot_threshold emits a provisional end-of-turn early so the LLM can
    #                       start before the final transcript lands
    #   eot_timeout_ms      hard ceiling on waiting for a turn end
    flux_eot_threshold: float = _f("FLUX_EOT_THRESHOLD", 0.7)
    flux_eager_eot_threshold: float = _f("FLUX_EAGER_EOT_THRESHOLD", 0.5)
    flux_eot_timeout_ms: int = _i("FLUX_EOT_TIMEOUT_MS", 3000)

    # Secondary providers for FallbackAdapter. Empty disables fallback.
    fallback_stt_model: str = os.getenv("FALLBACK_STT_MODEL", "")
    fallback_llm_model: str = os.getenv("FALLBACK_LLM_MODEL", "")
    fallback_tts_model: str = os.getenv("FALLBACK_TTS_MODEL", "")

    enable_fallback: bool = _b("ENABLE_FALLBACK", False)


@dataclass(frozen=True)
class RealismConfig:
    """How human the agent sounds.

    `expressive` uses the SDK's native markup layer: the LLM is taught the TTS
    provider's markup dialect and emits it inline, and the tags are stripped from
    transcripts. It only works on markup-capable providers (cartesia, inworld
    tts-2, xai, fishaudio, gemini) reached through LiveKit Inference. ElevenLabs is
    NOT markup-capable, so with ElevenLabs we fall back to prompt-authored SSML.
    """

    expressive: bool = _b("EXPRESSIVE", False)
    disfluencies: bool = _b("DISFLUENCIES", True)
    nonverbal_sounds: bool = _b("NONVERBAL_SOUNDS", True)
    pace: Literal["slow", "normal", "fast"] = os.getenv("PACE", "normal")  # type: ignore[assignment]

    # Prompt-authored SSML <break> tags, for providers without native markup.
    # Requires enable_ssml_parsing on the TTS; see providers.py.
    ssml_breaks: bool = _b("SSML_BREAKS", True)


@dataclass(frozen=True)
class TurnConfig:
    """Turn-taking and barge-in. These are the levers that decide whether the agent
    talks over people. Defaults follow the multimodal turn detector's tuned values.
    """

    # "v1" runs on LiveKit Inference (needs LiveKit creds); "v1-mini" runs locally on CPU.
    detector_version: Literal["v1", "v1-mini"] = os.getenv(  # type: ignore[assignment]
        "TURN_DETECTOR_VERSION", "v1"
    )
    local_fallback: bool = _b("TURN_DETECTOR_LOCAL_FALLBACK", True)

    # Endpointing. min_delay is how long we wait after speech stops before
    # committing the turn. The multimodal detector tolerates 0.3s.
    endpointing_mode: Literal["fixed", "dynamic"] = os.getenv(  # type: ignore[assignment]
        "ENDPOINTING_MODE", "fixed"
    )
    min_endpointing_delay: float = _f("MIN_ENDPOINTING_DELAY", 0.3)
    max_endpointing_delay: float = _f("MAX_ENDPOINTING_DELAY", 1.5)

    # Barge-in.
    interruptions_enabled: bool = _b("INTERRUPTIONS_ENABLED", True)
    min_interruption_duration: float = _f("MIN_INTERRUPTION_DURATION", 0.6)
    min_interruption_words: int = _i("MIN_INTERRUPTION_WORDS", 3)

    # If the agent is stopped by a cough or a backchannel and the user never
    # actually took the turn, resume instead of dying mid-sentence.
    resume_false_interruption: bool = _b("RESUME_FALSE_INTERRUPTION", True)
    false_interruption_timeout: float = _f("FALSE_INTERRUPTION_TIMEOUT", 2.0)

    # Window in which a short "mm-hm" / "yeah" counts as a backchannel, not a turn.
    backchannel_boundary: float = _f("BACKCHANNEL_BOUNDARY", 1.0)

    # Start generating before the turn is committed. preemptive_tts is the extra win
    # but costs a discarded synthesis when the user changes direction mid-sentence.
    preemptive_generation: bool = _b("PREEMPTIVE_GENERATION", True)
    preemptive_tts: bool = _b("PREEMPTIVE_TTS", False)


@dataclass(frozen=True)
class Settings:
    providers: ProviderConfig = field(default_factory=ProviderConfig)
    realism: RealismConfig = field(default_factory=RealismConfig)
    turns: TurnConfig = field(default_factory=TurnConfig)

    # Operational
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    agent_name: str = os.getenv("AGENT_NAME", "")
    max_tool_steps: int = _i("MAX_TOOL_STEPS", 3)
    noise_cancellation: bool = _b("NOISE_CANCELLATION", True)

    def missing_credentials(self) -> list[str]:
        """Credentials required by the selected providers but absent.

        Used at startup so the app never looks operational without real keys.
        """
        required: set[str] = set()
        p = self.providers

        needs_livekit_inference = (
            p.stt == "inference"
            or p.llm == "inference"
            or p.tts == "inference"
            or self.turns.detector_version == "v1"
        )
        if needs_livekit_inference:
            required |= {"LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"}
        if p.stt in ("deepgram_flux", "deepgram_nova"):
            required.add("DEEPGRAM_API_KEY")
        if p.llm == "openai":
            required.add("OPENAI_API_KEY")
        if p.tts == "elevenlabs":
            required.add("ELEVEN_API_KEY")
        if p.tts == "cartesia":
            required.add("CARTESIA_API_KEY")

        return sorted(k for k in required if not os.getenv(k))


settings = Settings()
