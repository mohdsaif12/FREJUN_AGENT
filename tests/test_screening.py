"""Tests for the screening logic that must not silently break.

These cover the rules that protect the business, not the SDK's behaviour:
  * repeated tool calls do not duplicate data (the LLM will repeat them)
  * a tenant switch cannot be bypassed by the model ignoring the prompt
  * eligibility never returns a status it was not given evidence for
  * the credential gate actually blocks startup
"""

from __future__ import annotations

import dataclasses as dc

import pytest
from livekit.agents import ToolError
from livekit.agents.llm import utils as llm_utils

from voice_agent.config import ProviderConfig, RealismConfig, Settings
from voice_agent.prompts.recruiter import ScreeningBrief, build_instructions
from voice_agent.providers import expressive_is_effective
from voice_agent.tools.screening import (
    SCREENING_TOOLS,
    CandidateRecord,
    SessionData,
)


class FakeRunContext:
    """Minimal stand-in; the tools only touch userdata."""

    def __init__(self, userdata: SessionData) -> None:
        self.userdata = userdata


def _ctx(**brief_kwargs) -> FakeRunContext:
    brief = ScreeningBrief(**brief_kwargs)
    return FakeRunContext(SessionData(brief=brief, call_id="test-call"))


def _tool(name: str):
    for t in SCREENING_TOOLS:
        schema = llm_utils.build_legacy_openai_schema(t, internally_tagged=True)
        if schema["name"] == name:
            return t
    raise AssertionError(f"no tool named {name}")


# --------------------------------------------------------------------------- #
# CandidateRecord.merge
# --------------------------------------------------------------------------- #

def test_merge_reports_only_changed_fields():
    rec = CandidateRecord()
    assert set(rec.merge(candidate_name="Riya", total_experience_years=6)) == {
        "candidate_name",
        "total_experience_years",
    }


def test_merge_is_idempotent():
    rec = CandidateRecord()
    rec.merge(candidate_name="Riya", key_skills=["Python"])
    # The model re-sending the same record must be a no-op.
    assert rec.merge(candidate_name="Riya", key_skills=["Python"]) == []


def test_merge_ignores_none_rather_than_clearing():
    rec = CandidateRecord(candidate_name="Riya")
    rec.merge(candidate_name=None)
    assert rec.candidate_name == "Riya"


def test_merge_appends_new_skills_without_duplicating():
    rec = CandidateRecord()
    rec.merge(key_skills=["Python", "Go"])
    rec.merge(key_skills=["Go", "Postgres"])
    assert rec.key_skills == ["Python", "Go", "Postgres"]


# --------------------------------------------------------------------------- #
# Tenant switches are enforced in code, not only in the prompt
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_compensation_is_dropped_when_disabled():
    ctx = _ctx(ask_compensation=False)
    await _tool("save_candidate_details")(
        ctx,
        current_compensation="30 LPA",
        expected_compensation="40 LPA",
    )
    assert ctx.userdata.candidate.current_compensation is None
    assert ctx.userdata.candidate.expected_compensation is None


@pytest.mark.asyncio
async def test_compensation_is_kept_when_enabled():
    ctx = _ctx(ask_compensation=True)
    await _tool("save_candidate_details")(ctx, current_compensation="30 LPA")
    assert ctx.userdata.candidate.current_compensation == "30 LPA"


def test_prompt_forbids_compensation_when_disabled():
    text = build_instructions(ScreeningBrief(ask_compensation=False))
    assert "must NOT ask about compensation" in text


# --------------------------------------------------------------------------- #
# Eligibility
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_eligibility_refuses_without_experience():
    ctx = _ctx()
    with pytest.raises(ToolError):
        await _tool("check_eligibility")(ctx)


@pytest.mark.asyncio
async def test_eligibility_not_qualified_below_minimum():
    # State the requirement in the test rather than relying on the demo default,
    # so changing the demo role cannot silently invert what this asserts.
    ctx = _ctx(must_haves=["4+ years building web interfaces"])
    ctx.userdata.candidate.merge(relevant_experience_years=2, key_skills=["Python"])
    result = await _tool("check_eligibility")(ctx)
    assert result["status"] == "not_qualified"


@pytest.mark.asyncio
async def test_eligibility_minimum_years_is_read_from_the_brief():
    """The threshold must come from the brief, not a constant in the code."""
    ctx = _ctx(must_haves=["1+ years building web interfaces"])
    ctx.userdata.candidate.merge(relevant_experience_years=2, key_skills=["React"])
    result = await _tool("check_eligibility")(ctx)
    assert result["status"] == "qualified"


@pytest.mark.asyncio
async def test_eligibility_qualified_with_years_and_skills():
    ctx = _ctx()
    ctx.userdata.candidate.merge(relevant_experience_years=7, key_skills=["Go"])
    result = await _tool("check_eligibility")(ctx)
    assert result["status"] == "qualified"


@pytest.mark.asyncio
async def test_eligibility_needs_review_without_skills():
    ctx = _ctx()
    ctx.userdata.candidate.merge(relevant_experience_years=7)
    result = await _tool("check_eligibility")(ctx)
    assert result["status"] == "needs_review"


@pytest.mark.asyncio
async def test_eligibility_result_is_marked_internal():
    ctx = _ctx()
    ctx.userdata.candidate.merge(relevant_experience_years=7, key_skills=["Go"])
    result = await _tool("check_eligibility")(ctx)
    assert "internal_only" in result


# --------------------------------------------------------------------------- #
# Callback / open questions
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_callback_is_idempotent():
    ctx = _ctx()
    first = await _tool("schedule_callback")(ctx, preferred_time="tomorrow after 6pm")
    second = await _tool("schedule_callback")(ctx, preferred_time="friday")
    assert first["scheduled"] is True
    assert second.get("duplicate") is True
    # The first answer stands; a repeat call must not overwrite it.
    assert ctx.userdata.callback_requested_at == "tomorrow after 6pm"


@pytest.mark.asyncio
async def test_open_questions_deduplicate():
    ctx = _ctx()
    await _tool("note_open_question")(ctx, question="What is the salary band?")
    await _tool("note_open_question")(ctx, question="What is the salary band?")
    assert ctx.userdata.candidate.open_questions == ["What is the salary band?"]


@pytest.mark.asyncio
async def test_job_details_declare_what_is_unknown():
    ctx = _ctx()
    result = await _tool("get_job_details")(ctx)
    # The model must be told absence is not permission to invent.
    assert "salary range" in result["not_available"]


# --------------------------------------------------------------------------- #
# Tool schemas
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("tool", SCREENING_TOOLS)
def test_every_tool_has_a_valid_described_schema(tool):
    schema = llm_utils.build_legacy_openai_schema(tool, internally_tagged=True)
    assert schema["name"]
    assert schema["description"].strip()
    for param, spec in schema.get("parameters", {}).get("properties", {}).items():
        assert spec.get("description"), f"{schema['name']}.{param} has no description"


# --------------------------------------------------------------------------- #
# Configuration safety
# --------------------------------------------------------------------------- #

def test_credential_gate_lists_missing_keys(monkeypatch):
    for key in ("OPENAI_API_KEY", "DEEPGRAM_API_KEY", "ELEVEN_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    s = Settings(
        providers=ProviderConfig(stt="deepgram_flux", llm="openai", tts="elevenlabs"),
    )
    missing = s.missing_credentials()
    assert {"OPENAI_API_KEY", "DEEPGRAM_API_KEY", "ELEVEN_API_KEY"} <= set(missing)


def test_credential_gate_passes_when_keys_present(monkeypatch):
    for key in ("OPENAI_API_KEY", "DEEPGRAM_API_KEY", "ELEVEN_API_KEY"):
        monkeypatch.setenv(key, "x")
    s = Settings(
        providers=ProviderConfig(stt="deepgram_flux", llm="openai", tts="elevenlabs"),
    )
    # v1 turn detector still needs LiveKit credentials.
    assert set(s.missing_credentials()) <= {"LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"}


def test_expressive_is_not_claimed_on_elevenlabs():
    """ElevenLabs is not markup-capable; expressive must report itself inactive."""
    providers_cfg = ProviderConfig(tts="elevenlabs")
    realism = dc.replace(RealismConfig(), expressive=True)
    assert expressive_is_effective(providers_cfg, realism) is False


@pytest.mark.parametrize(
    "model",
    [
        "inworld/inworld-tts-2",
        "inworld/inworld-tts-2-flash",
        "cartesia/sonic-3",
        "fishaudio/s1",
        "gemini/tts",
        "xai/voice",
    ],
)
def test_expressive_is_effective_on_markup_capable_inference_models(model):
    providers_cfg = ProviderConfig(tts="inference", inference_tts_model=model)
    realism = dc.replace(RealismConfig(), expressive=True)
    assert expressive_is_effective(providers_cfg, realism) is True


def test_expressive_is_not_effective_on_old_inworld_model():
    """Only inworld tts-2 onwards supports markup; tts-1 does not."""
    providers_cfg = ProviderConfig(tts="inference", inference_tts_model="inworld/inworld-tts-1")
    realism = dc.replace(RealismConfig(), expressive=True)
    assert expressive_is_effective(providers_cfg, realism) is False


def test_expressive_is_effective_on_direct_cartesia_plugin():
    """Cartesia's own plugin declares a markup dialect, so expressive works on a
    direct Cartesia key without going through LiveKit Inference."""
    providers_cfg = ProviderConfig(tts="cartesia")
    realism = dc.replace(RealismConfig(), expressive=True)
    assert expressive_is_effective(providers_cfg, realism) is True


def test_cartesia_requires_its_own_key(monkeypatch):
    monkeypatch.delenv("CARTESIA_API_KEY", raising=False)
    s = Settings(providers=ProviderConfig(tts="cartesia"))
    assert "CARTESIA_API_KEY" in s.missing_credentials()


@pytest.mark.parametrize("mode", ["expr", "ssml", "none"])
def test_realism_block_has_no_unformatted_placeholders(mode):
    """A {pause} left in a non-f-string would be read aloud as literal text."""
    from voice_agent.prompts.realism import realism_block

    text = realism_block(pause_markup=mode, nonverbal=False)
    for placeholder in ("{pause}", "{long_pause}", "{joke_line}"):
        assert placeholder not in text


@pytest.mark.parametrize("mode", ["expr", "ssml", "none"])
def test_prompt_contains_no_pause_markup_at_all(mode):
    """The prompt must not teach markup or fillers.

    Hesitations are injected deterministically downstream. When the prompt also
    asked for them the output doubled up - an observed turn read
    "been, um <break/> working with um, web interfaces" - and pause markup leaked
    into the audio as spoken text.
    """
    from voice_agent.prompts.realism import realism_block

    text = realism_block(pause_markup=mode, nonverbal=False)
    assert "<expr" not in text
    assert "<break" not in text
    # No QUOTED example line may end in an ellipsis - the model copies those,
    # and the voice reads them as "dot dot dot". The standalone instruction
    # telling it not to write "..." is of course allowed to contain one.
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('"') and "Do NOT" not in stripped:
            assert not stripped.rstrip('"').endswith("..."), stripped


def test_prompt_forbids_the_model_writing_its_own_fillers():
    from voice_agent.prompts.realism import realism_block

    text = realism_block(pause_markup="expr", nonverbal=False)
    assert 'Do NOT write "um"' in text


def test_prompt_requires_a_space_after_a_full_stop():
    """"clean.You'd" makes the TTS pronounce the period as the word "dot"."""
    from voice_agent.prompts.realism import realism_block

    text = realism_block(pause_markup="expr", nonverbal=False)
    assert "space after a full stop" in text


def test_professional_register_bans_over_expression():
    from voice_agent.prompts.realism import realism_block

    text = realism_block(pause_markup="expr", nonverbal=False)
    # The emotion labels that produced "ohhh coool" must be explicitly excluded.
    assert "excited" in text and "Do NOT use excited" in text
