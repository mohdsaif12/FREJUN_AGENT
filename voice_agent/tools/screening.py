"""Screening tools for the recruitment agent.

Design rules that apply to every tool here:
  * Inputs are validated before anything is written. The LLM is an untrusted caller.
  * The LLM never gets to express a query. Each tool is a fixed operation.
  * Returns are structured and small. Returning prose invites the model to read it
    out loud.
  * Errors raise ToolError with a short, speakable message. Never swallow silently.
  * Writes are idempotent where the LLM might repeat them, which it will.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from livekit.agents import RunContext, ToolError, function_tool
from pydantic import Field

from .. import reporting
from ..prompts.recruiter import ScreeningBrief

logger = logging.getLogger("voice_agent.tools")

QualificationStatus = Literal["qualified", "needs_review", "not_qualified"]


@dataclass
class CandidateRecord:
    """What we collect over the call. Nothing here is required up front."""

    candidate_name: str | None = None
    total_experience_years: float | None = None
    relevant_experience_years: float | None = None
    current_role: str | None = None
    current_employer: str | None = None
    key_skills: list[str] = field(default_factory=list)
    current_location: str | None = None
    notice_period: str | None = None
    earliest_start_date: str | None = None
    willing_to_relocate: bool | None = None
    current_compensation: str | None = None
    expected_compensation: str | None = None
    interested: bool | None = None

    # Set by check_eligibility; never spoken to the candidate.
    qualification_status: QualificationStatus | None = None
    qualification_reasons: list[str] = field(default_factory=list)

    # Questions we could not answer, for the human team to follow up.
    open_questions: list[str] = field(default_factory=list)

    def merge(self, **updates: Any) -> list[str]:
        """Apply non-null updates. Returns the names of fields actually changed.

        Merging rather than replacing is what makes repeated calls safe: the model
        tends to re-send the whole record each time it learns one new thing.
        """
        changed: list[str] = []
        for key, value in updates.items():
            if value is None:
                continue
            if not hasattr(self, key):
                continue
            if key == "key_skills" and isinstance(value, list):
                new = [s for s in value if s not in self.key_skills]
                if new:
                    self.key_skills.extend(new)
                    changed.append(key)
                continue
            if getattr(self, key) != value:
                setattr(self, key, value)
                changed.append(key)
        return changed


@dataclass
class SessionData:
    """Per-call state. One instance per session, passed as AgentSession userdata."""

    brief: ScreeningBrief
    candidate: CandidateRecord = field(default_factory=CandidateRecord)
    call_id: str = ""
    tenant_id: str = ""
    business_id: str = ""

    callback_requested_at: str | None = None
    ended_reason: str | None = None

    # Turn-by-turn record, appended by the agent so a demo UI can show the call
    # as it happens. Not used by any tool, and never fed back to the model.
    transcript: list[dict[str, str]] = field(default_factory=list)
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def snapshot(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tenant_id": self.tenant_id,
            "business_id": self.business_id,
            "started_at": self.started_at,
            "brief": {
                "company_name": self.brief.company_name,
                "job_role": self.brief.job_role,
                "job_location": self.brief.job_location,
                "recruiter_name": self.brief.recruiter_name,
                "ask_compensation": self.brief.ask_compensation,
            },
            "candidate": asdict(self.candidate),
            "callback_requested_at": self.callback_requested_at,
            "ended_reason": self.ended_reason,
            "transcript": list(self.transcript),
        }


def _data(ctx: RunContext) -> SessionData:
    data = ctx.userdata
    if not isinstance(data, SessionData):
        raise ToolError("Session is not set up correctly.")
    return data


@function_tool()
async def save_candidate_details(
    ctx: RunContext,
    candidate_name: Annotated[
        str | None, Field(description="The candidate's name as they said it.")
    ] = None,
    total_experience_years: Annotated[
        float | None,
        Field(description="Total years of work experience. Numeric, e.g. 6 or 6.5.", ge=0, le=60),
    ] = None,
    relevant_experience_years: Annotated[
        float | None,
        Field(description="Years of experience relevant to this role.", ge=0, le=60),
    ] = None,
    current_role: Annotated[
        str | None, Field(description="Their current job title.")
    ] = None,
    current_employer: Annotated[
        str | None, Field(description="Their current company, if they said it.")
    ] = None,
    key_skills: Annotated[
        list[str] | None,
        Field(description="Specific skills or technologies they named."),
    ] = None,
    current_location: Annotated[
        str | None, Field(description="City or region they are based in.")
    ] = None,
    notice_period: Annotated[
        str | None, Field(description="Notice period as they described it, e.g. '2 months'.")
    ] = None,
    earliest_start_date: Annotated[
        str | None, Field(description="Earliest start, as they described it.")
    ] = None,
    willing_to_relocate: Annotated[
        bool | None, Field(description="Only if they were actually asked.")
    ] = None,
    current_compensation: Annotated[
        str | None,
        Field(description="Only if compensation questions are enabled for this role."),
    ] = None,
    expected_compensation: Annotated[
        str | None,
        Field(description="Only if compensation questions are enabled for this role."),
    ] = None,
    interested: Annotated[
        bool | None, Field(description="Whether they want to proceed with the role.")
    ] = None,
) -> dict[str, Any]:
    """Save what you have learned about the candidate.

    Call this as soon as you learn something, not once at the end - calls drop. Pass
    only the fields you actually learned this turn; leave the rest out. Calling it
    repeatedly is safe and expected.
    """
    data = _data(ctx)

    # Enforce the tenant's switches here, not just in the prompt. A model that
    # ignores an instruction must not be able to persist the result.
    if not data.brief.ask_compensation and (current_compensation or expected_compensation):
        logger.warning(
            "compensation rejected: disabled for this brief",
            extra={"call_id": data.call_id},
        )
        current_compensation = None
        expected_compensation = None

    changed = data.candidate.merge(
        candidate_name=candidate_name,
        total_experience_years=total_experience_years,
        relevant_experience_years=relevant_experience_years,
        current_role=current_role,
        current_employer=current_employer,
        key_skills=key_skills,
        current_location=current_location,
        notice_period=notice_period,
        earliest_start_date=earliest_start_date,
        willing_to_relocate=willing_to_relocate,
        current_compensation=current_compensation,
        expected_compensation=expected_compensation,
        interested=interested,
    )

    logger.info(
        "candidate details saved",
        extra={"call_id": data.call_id, "fields_changed": changed},
    )
    # Mirror the record out to any local listener (the demo UI). Fire-and-forget.
    reporting.publish(data)

    # Deliberately terse: a verbose return gets read out loud.
    return {"saved": True, "fields_updated": changed}


@function_tool()
async def get_job_details(ctx: RunContext) -> dict[str, Any]:
    """Get the facts about the role you are calling about.

    Use this when the candidate asks about the role and you need to be precise.
    Anything not in the result is something you do not know.
    """
    brief = _data(ctx).brief
    return {
        "company_name": brief.company_name,
        "job_role": brief.job_role,
        "location": brief.job_location,
        "summary": brief.job_summary,
        "requirements": brief.must_haves,
        # Stated explicitly so the model does not treat absence as permission.
        "not_available": [
            "salary range",
            "benefits",
            "interview process",
            "team size",
            "start timeline",
        ],
    }


@function_tool()
async def check_eligibility(ctx: RunContext) -> dict[str, Any]:
    """Score the candidate against this role's requirements.

    Call once you know roughly their experience level. The result is for the
    recruitment team - never tell the candidate the outcome, and never imply it.
    """
    data = _data(ctx)
    cand = data.candidate
    brief = data.brief

    if cand.total_experience_years is None and cand.relevant_experience_years is None:
        raise ToolError("Not enough information yet - ask about their experience first.")

    reasons: list[str] = []
    years = cand.relevant_experience_years or cand.total_experience_years or 0.0

    # Minimum years are parsed from the brief rather than hardcoded, so the rule
    # follows the tenant's configuration.
    min_years = 0.0
    for req in brief.must_haves:
        digits = "".join(c for c in req if c.isdigit() or c == ".")
        if digits and "year" in req.lower():
            try:
                min_years = max(min_years, float(digits))
            except ValueError:
                pass

    meets_years = years >= min_years if min_years else True
    if min_years:
        reasons.append(
            f"{years:g} yrs relevant vs {min_years:g} required"
            + ("" if meets_years else " (below)")
        )

    has_skills = bool(cand.key_skills)
    if not has_skills:
        reasons.append("no specific skills captured")

    if cand.interested is False:
        status: QualificationStatus = "not_qualified"
        reasons.append("candidate not interested")
    elif not meets_years:
        status = "not_qualified"
    elif meets_years and has_skills:
        status = "qualified"
    else:
        status = "needs_review"

    cand.qualification_status = status
    cand.qualification_reasons = reasons
    logger.info(
        "eligibility checked",
        extra={"call_id": data.call_id, "status": status, "reasons": reasons},
    )
    reporting.publish(data)
    return {
        "status": status,
        "reasons": reasons,
        "internal_only": "Do not share this with the candidate.",
    }


@function_tool()
async def note_open_question(
    ctx: RunContext,
    question: Annotated[
        str, Field(description="The question the candidate asked, in their words.", min_length=3)
    ],
) -> dict[str, Any]:
    """Record a question you could not answer, so the human team follows up.

    Use this instead of guessing. Then tell the candidate you have passed it on.
    """
    data = _data(ctx)
    q = question.strip()
    if q not in data.candidate.open_questions:
        data.candidate.open_questions.append(q)
    reporting.publish(data)
    return {"noted": True, "total_open_questions": len(data.candidate.open_questions)}


@function_tool()
async def schedule_callback(
    ctx: RunContext,
    preferred_time: Annotated[
        str,
        Field(
            description="When the candidate said they are free, in their own words, "
            "e.g. 'tomorrow after 6pm' or 'Friday morning'.",
            min_length=2,
        ),
    ],
    reason: Annotated[
        str | None, Field(description="Why we are calling back, if they gave one.")
    ] = None,
) -> dict[str, Any]:
    """Request a callback at a time the candidate suggested.

    Use this when they say it is a bad time. Record the time, confirm it back in one
    short sentence, then end the call.
    """
    data = _data(ctx)
    if data.callback_requested_at:
        # Idempotent: the model often calls this twice while wrapping up.
        return {"scheduled": True, "preferred_time": data.callback_requested_at, "duplicate": True}

    data.callback_requested_at = preferred_time.strip()
    logger.info(
        "callback requested",
        extra={
            "call_id": data.call_id,
            "preferred_time": data.callback_requested_at,
            "reason": reason,
        },
    )
    # In the full platform this emits a callback.requested event to n8n. The agent
    # must not wait on that, so emission is fire-and-forget outside the audio path.
    reporting.publish(data)
    return {"scheduled": True, "preferred_time": data.callback_requested_at}


@function_tool()
async def end_call(
    ctx: RunContext,
    reason: Annotated[
        Literal[
            "screening_complete",
            "candidate_not_interested",
            "bad_time_callback_scheduled",
            "candidate_requested_end",
            "wrong_person",
        ],
        Field(description="Why the call is ending."),
    ],
) -> dict[str, Any]:
    """End the call gracefully.

    Say your goodbye first and let it finish, then call this. Do not call it
    mid-sentence.
    """
    data = _data(ctx)
    data.ended_reason = reason
    logger.info("call ending", extra={"call_id": data.call_id, "reason": reason})

    # Publish the finished record before the session is torn down, so the demo
    # UI has it even if the process exits straight after.
    await reporting.publish_now(data, final=True)

    # Let the farewell actually play out before tearing down the session, otherwise
    # the caller hears the line cut mid-word.
    await ctx.wait_for_playout()
    ctx.session.interrupt()

    summary = data.snapshot()
    summary["ended_at"] = datetime.now(timezone.utc).isoformat()
    logger.info("call summary", extra={"summary": summary})

    await ctx.session.aclose()
    return {"ended": True, "reason": reason}


SCREENING_TOOLS = [
    save_candidate_details,
    get_job_details,
    check_eligibility,
    note_open_question,
    schedule_callback,
    end_call,
]
