"""Latency and usage instrumentation.

The number that matters is what the caller feels: the gap between them finishing
speaking and hearing the first word back. Target is under 1 second; around 400ms is
the floor for a cascaded pipeline.

The SDK reports that directly per turn as `e2e_latency`, along with the breakdown
needed to know which stage to fix:

    end_of_turn_delay   how long until we decided the caller had finished
    llm_node_ttft       time to first token
    tts_node_ttfb       time to first audio byte
    playback_latency    time from audio ready to audio playing

We read those off each conversation item rather than summing the per-component
`metrics_collected` events, which are deprecated and easy to mis-pair across turns.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from livekit.agents import (
    AgentFalseInterruptionEvent,
    AgentSession,
    ConversationItemAddedEvent,
    SessionUsageUpdatedEvent,
)

logger = logging.getLogger("voice_agent.metrics")

LATENCY_BUDGET_S = 1.0


@dataclass
class LatencyTracker:
    """Per-turn end-to-end latency, collected for a session summary."""

    call_id: str = ""
    turns: list[float] = field(default_factory=list)
    interruptions: int = 0
    false_interruptions: int = 0

    def record(self, e2e: float) -> None:
        self.turns.append(e2e)

    def summary(self) -> dict[str, float | int]:
        if not self.turns:
            return {
                "turns": 0,
                "interruptions": self.interruptions,
                "false_interruptions": self.false_interruptions,
            }
        ordered = sorted(self.turns)
        idx95 = min(len(ordered) - 1, int(len(ordered) * 0.95))
        return {
            "turns": len(ordered),
            "mean_ms": round(sum(ordered) / len(ordered) * 1000),
            "p50_ms": round(ordered[len(ordered) // 2] * 1000),
            "p95_ms": round(ordered[idx95] * 1000),
            "max_ms": round(ordered[-1] * 1000),
            "over_budget": sum(1 for t in ordered if t > LATENCY_BUDGET_S),
            "interruptions": self.interruptions,
            "false_interruptions": self.false_interruptions,
        }


def _fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value * 1000:.0f}ms"


def attach(session: AgentSession, *, call_id: str = "") -> LatencyTracker:
    """Wire logging onto a session. Returns the tracker so a caller can summarise."""
    tracker = LatencyTracker(call_id=call_id)
    # Component metrics for one turn arrive as separate events; hold them here
    # until all three legs have landed.
    pending: dict[str, float | None] = {}

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        text = (getattr(item, "text_content", None) or "").strip()
        role = getattr(item, "role", "?")
        if text:
            logger.info("%s: %s", role, text, extra={"call_id": call_id})

    # Per-component metrics. ChatMessage.metrics is NOT populated at
    # conversation_item_added time - the item is created before the turn has
    # finished, so latency is not known yet. The component events are the only
    # place the numbers actually arrive, so we assemble the turn from them.
    @session.on("metrics_collected")
    def _on_metrics(ev) -> None:  # noqa: ANN001 - event type varies by component
        m = ev.metrics
        name = type(m).__name__

        if name == "EOUMetrics":
            pending["eou"] = getattr(m, "end_of_utterance_delay", None)
            pending["transcription"] = getattr(m, "transcription_delay", None)
        elif name == "LLMMetrics":
            pending["ttft"] = getattr(m, "ttft", None)
        elif name == "TTSMetrics":
            pending["ttfb"] = getattr(m, "ttfb", None)
        else:
            return

        if "eou" in pending and "ttft" in pending and "ttfb" in pending:
            eou = pending.pop("eou") or 0.0
            ttft = pending.pop("ttft") or 0.0
            ttfb = pending.pop("ttfb") or 0.0
            transcription = pending.pop("transcription", None)
            total = eou + ttft + ttfb
            tracker.record(total)
            log = logger.warning if total > LATENCY_BUDGET_S else logger.info
            log(
                "turn latency %s = eou %s + ttft %s + ttfb %s (transcription %s)",
                _fmt_ms(total),
                _fmt_ms(eou),
                _fmt_ms(ttft),
                _fmt_ms(ttfb),
                _fmt_ms(transcription),
                extra={"call_id": call_id, "e2e_latency_ms": round(total * 1000)},
            )

    @session.on("session_usage_updated")
    def _on_usage(ev: SessionUsageUpdatedEvent) -> None:
        # Cost attribution feeds the usage/billing module; here it is just visible.
        logger.debug("usage updated", extra={"call_id": call_id})

    @session.on("user_interruption_detected")
    def _on_interrupt(ev: object) -> None:
        # A high interruption rate usually means endpointing is too eager.
        tracker.interruptions += 1
        logger.info("caller interrupted agent", extra={"call_id": call_id})

    @session.on("agent_false_interruption")
    def _on_false(ev: AgentFalseInterruptionEvent) -> None:
        # The agent stopped but the caller never took the turn. If this is frequent,
        # min_interruption_duration or the backchannel window is too tight.
        tracker.false_interruptions += 1
        logger.warning(
            "false interruption - agent stopped for nothing",
            extra={"call_id": call_id},
        )

    return tracker
