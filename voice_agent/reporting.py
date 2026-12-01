"""Push the in-call candidate record to a local listener (the demo UI).

Why this exists: the record the agent builds during a call lives only in
`SessionData` for the lifetime of the session. For a demo we want to *see* it,
both as it fills and once the call ends, without a database.

Rules:
  * Never block the audio path. Every publish is fire-and-forget on its own task,
    with a short timeout, and a failure is logged at debug and dropped.
  * Disabled unless DEMO_RESULTS_URL is set, so production paths are untouched.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Protocol

logger = logging.getLogger("voice_agent.reporting")

_TIMEOUT_S = 3.0


class _HasSnapshot(Protocol):
    call_id: str

    def snapshot(self) -> dict[str, Any]: ...


def base_url() -> str:
    return os.getenv("DEMO_RESULTS_URL", "").strip().rstrip("/")


def enabled() -> bool:
    return bool(base_url())


async def _post(path: str, payload: dict[str, Any]) -> None:
    import aiohttp

    url = f"{base_url()}{path}"
    try:
        timeout = aiohttp.ClientTimeout(total=_TIMEOUT_S)
        async with aiohttp.ClientSession(timeout=timeout) as http:
            async with http.post(url, json=payload) as resp:
                if resp.status >= 400:
                    logger.debug("report %s -> HTTP %s", url, resp.status)
    except Exception as exc:  # the demo listener being down must never matter
        logger.debug("report %s failed: %s", url, exc)


def publish(data: _HasSnapshot, *, final: bool = False) -> None:
    """Send the current record. Returns immediately.

    Safe to call on every tool invocation: the listener replaces its copy.
    """
    if not enabled():
        return
    call_id = getattr(data, "call_id", "") or "console"
    payload = data.snapshot()
    payload["final"] = final
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    task = loop.create_task(_post(f"/api/calls/{call_id}/snapshot", payload))
    # Hold a reference so the task is not garbage collected mid-flight.
    _inflight.add(task)
    task.add_done_callback(_inflight.discard)


_inflight: set[asyncio.Task[None]] = set()


async def publish_now(data: _HasSnapshot, *, final: bool = False) -> None:
    """Awaitable variant, for shutdown where the loop is about to close."""
    if not enabled():
        return
    payload = data.snapshot()
    payload["final"] = final
    call_id = getattr(data, "call_id", "") or "console"
    await _post(f"/api/calls/{call_id}/snapshot", payload)
