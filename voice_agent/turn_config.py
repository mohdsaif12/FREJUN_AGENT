"""Turn-taking, barge-in and latency settings, in one place.

These are the settings that decide whether the agent feels like a conversation
partner or like an IVR. They are deliberately centralised: tuning them per-call
from scattered call sites is how agents end up inconsistently rude.

Reference points measured by LiveKit on their own benchmark (false-cutoff rate at
a 300ms endpointing budget):
    plain VAD (silence timer)      > 55%
    text-only semantic detector      12.9%
    multimodal turn detector v1       9.9%
A text transcript cannot distinguish "a large pizza and..." (still going) from
"a large pizza and garlic bread." (done) - only the audio prosody can. That is why
the detector below is the audio+text model and not an STT/VAD mode.
"""

from __future__ import annotations

from livekit.agents import (
    EndpointingOptions,
    ExpressiveOptions,
    InterruptionOptions,
    PreemptiveGenerationOptions,
    SpeechSteeringOptions,
    TurnHandlingOptions,
    inference,
)

from .config import RealismConfig, TurnConfig


def build_turn_handling(cfg: TurnConfig) -> TurnHandlingOptions:
    """Assemble TurnHandlingOptions from config.

    Note the detector is passed as an instance, not a mode string. The string modes
    ("vad", "stt") are the degraded paths and exist mainly for realtime models.
    """
    detector = inference.TurnDetector(
        version=cfg.detector_version,
        # If LiveKit Inference is unreachable mid-call, drop to the local model
        # rather than losing turn detection entirely.
        local_fallback=cfg.local_fallback,
    )

    return TurnHandlingOptions(
        turn_detection=detector,
        endpointing=EndpointingOptions(
            mode=cfg.endpointing_mode,
            min_delay=cfg.min_endpointing_delay,
            max_delay=cfg.max_endpointing_delay,
        ),
        interruption=InterruptionOptions(
            enabled=cfg.interruptions_enabled,
            # "adaptive" weighs whether the incoming speech is a real turn attempt;
            # "vad" fires on any voiced audio and is what makes agents twitchy.
            mode="adaptive",
            min_duration=cfg.min_interruption_duration,
            min_words=cfg.min_interruption_words,
            # Drop audio captured while the agent was uninterruptible so a mid-tool
            # cough does not get replayed as the user's next turn.
            discard_audio_if_uninterruptible=True,
            resume_false_interruption=cfg.resume_false_interruption,
            false_interruption_timeout=cfg.false_interruption_timeout,
            # A short "mm-hm" inside this window is a backchannel, not a turn.
            backchannel_boundary=cfg.backchannel_boundary,
        ),
        preemptive_generation=PreemptiveGenerationOptions(
            enabled=cfg.preemptive_generation,
            preemptive_tts=cfg.preemptive_tts,
        ),
    )


def build_expressive(realism: RealismConfig) -> bool | ExpressiveOptions:
    """Native expressive mode config.

    When active, the SDK injects the TTS provider's markup vocabulary into the LLM
    system prompt, the LLM writes tags inline, and the tags are stripped before they
    reach transcripts. We only steer; we never author the dialect ourselves.
    """
    if not realism.expressive:
        return False

    return ExpressiveOptions(
        speech_steering=SpeechSteeringOptions(
            # Native filler words and restarts, rather than prompt-coaxed ones.
            disfluencies=realism.disfluencies,
            nonverbal_sounds=realism.nonverbal_sounds,
            pace=realism.pace,
        )
    )
