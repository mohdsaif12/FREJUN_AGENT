"""Tests for deterministic disfluency injection.

The behaviour under test is the fix for a measured failure: prompting the LLM for
fillers yielded 1 per 12 turns, all turn-initial, and zero restarts. These tests
pin the properties the prompt could not deliver - rate, placement, and safety.
"""

from __future__ import annotations

import re

import pytest

from voice_agent.disfluency import (
    DisfluencyConfig,
    DisfluencyInjector,
    config_from_env,
)

TURNS = [
    "So it is the main customer-facing app, React and TypeScript mostly.",
    "How long have you been working with React for?",
    "That is basically what this team does day to day.",
    "Are you based in Bangalore or somewhere nearby?",
    "They are pretty React heavy so that lines up well with your background.",
    "When could you realistically start if things lined up?",
    "The recruitment team will review everything and follow up with you.",
    "Yeah that is pretty close to what the hiring manager described.",
]


def _run(text: str, **kw) -> str:
    inj = DisfluencyInjector(DisfluencyConfig(**kw))
    return inj.feed(text) + inj.flush()


def test_zero_tendency_is_exact_identity():
    for turn in TURNS:
        assert _run(turn, tendency=0) == turn


def test_streaming_matches_whole_string_at_every_chunk_size():
    """LLM tokens split words; chunking must not change the result."""
    text = TURNS[0]
    whole = _run(text, tendency=0.5, seed=42)
    for size in (1, 2, 3, 7, 13):
        inj = DisfluencyInjector(DisfluencyConfig(tendency=0.5, seed=42))
        streamed = "".join(
            inj.feed(text[i : i + size]) for i in range(0, len(text), size)
        )
        streamed += inj.flush()
        assert streamed == whole, f"chunk size {size} diverged"


def test_no_words_are_lost_or_reordered():
    """Stripping injections must recover the original word sequence."""
    for turn in TURNS:
        out = _run(turn, tendency=0.9, seed=3)
        cleaned = re.sub(r"\b(?:um|uh|er),\s*", "", out)
        cleaned = re.sub(r"\b(\S+)-\s+\1", r"\1", cleaned)
        assert cleaned.split() == turn.split()


def test_rate_lands_in_a_human_plausible_band():
    """Human spontaneous speech is ~6 disfluencies per 100 words (Fox Tree 1995).

    We aim slightly under, since this is a professional call and the LLM
    contributes a few of its own.
    """
    words = injections = 0
    for trial in range(60):
        for turn in TURNS:
            inj = DisfluencyInjector(DisfluencyConfig(tendency=0.5, seed=trial))
            inj.feed(turn)
            inj.flush()
            words += len(turn.split())
            injections += inj.injected_count
    per_100 = injections / words * 100
    assert 2.0 <= per_100 <= 7.0, f"{per_100:.1f} per 100 words is out of band"


def test_rate_increases_monotonically_with_tendency():
    """Unlike a prompt, the dial must actually control the rate."""

    def rate(tendency: float) -> float:
        words = injections = 0
        for trial in range(40):
            for turn in TURNS:
                inj = DisfluencyInjector(
                    DisfluencyConfig(tendency=tendency, seed=trial)
                )
                inj.feed(turn)
                inj.flush()
                words += len(turn.split())
                injections += inj.injected_count
        return injections / words

    rates = [rate(t) for t in (0.1, 0.4, 0.8)]
    assert rates[0] < rates[1] < rates[2], rates


def test_never_splits_a_phrasal_verb():
    """"lines up" must not become "lines um, up" - no speaker does that."""
    bad = re.compile(
        r"\b(?:um|uh|er),\s+(?:up|down|out|off|over|back|to|for|of|in|on|at|and|or|the|a)\b"
    )
    for trial in range(200):
        for turn in TURNS:
            out = _run(turn, tendency=1.0, seed=trial)
            assert not bad.search(out), out


def test_never_injects_into_numbers_or_emails():
    text = "Call me on 9876543210 or email saif@example.com about 12 roles today"
    for trial in range(200):
        out = _run(text, tendency=1.0, seed=trial)
        assert "9876543210" in out
        assert "saif@example.com" in out
        assert not re.search(r"\b(?:um|uh|er),\s+\d", out)


def test_does_not_front_load_the_turn():
    """The LLM already over-produces turn-initial fillers; we must not add more."""
    for trial in range(200):
        for turn in TURNS:
            out = _run(turn, tendency=1.0, seed=trial)
            assert not re.match(r"^\s*(?:um|uh|er),", out), out


def test_repetitions_are_short_single_words():
    """A stutter on a long compound is more than a hesitation."""
    for trial in range(200):
        for turn in TURNS:
            out = _run(turn, tendency=1.0, seed=trial)
            for stem in re.findall(r"(\S+)-\s+\1", out):
                assert len(stem) <= 9 and "-" not in stem, stem


def test_seed_makes_output_reproducible():
    text = TURNS[4]
    assert _run(text, tendency=0.7, seed=11) == _run(text, tendency=0.7, seed=11)


def test_config_from_env_tolerates_junk():
    env = {
        "DISFLUENCY_TENDENCY": "not-a-number",
        "DISFLUENCY_MIN_GAP_WORDS": "",
        "DISFLUENCY_SEED": "abc",
    }
    cfg = config_from_env(lambda k, d=None: env.get(k, d))
    assert cfg.tendency == 0.5
    assert cfg.min_gap_words == 6
    assert cfg.seed is None


# --------------------------------------------------------------------------- #
# Speech sanitisation: punctuation a TTS pronounces literally
# --------------------------------------------------------------------------- #

from voice_agent.disfluency import sanitize_for_speech  # noqa: E402


@pytest.mark.parametrize(
    "raw",
    [
        "And the team is pretty small, so...",
        "the Frontend Developer role\u2014just checking if now is good?",
        "where you are coming from\u2026how long have you been doing this?",
        "I mean if you have done React, then....",
        "It is about, \u2013 well, it is mostly the UI.",
    ],
)
def test_sanitizer_removes_literally_pronounced_punctuation(raw):
    out = sanitize_for_speech(raw)
    for bad in ("...", "\u2026", "\u2014", "\u2013"):
        assert bad not in out, f"{bad!r} survived in {out!r}"


def test_sanitizer_keeps_a_space_after_a_substituted_comma():
    out = sanitize_for_speech("coming from\u2026how long")
    assert ", how" in out


def test_sanitizer_preserves_ordinary_commas_and_words():
    text = "So it is the main app, React and TypeScript mostly."
    assert sanitize_for_speech(text) == text


def test_sanitizer_runs_even_when_injection_is_disabled():
    """The ellipsis comes from the model, not the injector, so disabling
    injection must not re-expose it."""
    inj = DisfluencyInjector(DisfluencyConfig(tendency=0))
    out = inj.feed("the team is small, so... yeah. ") + inj.flush()
    assert "..." not in out
    assert "yeah" in out


def test_ellipsis_split_across_stream_chunks_is_still_removed():
    text = "the team is pretty small, so... yeah."
    for size in (1, 2, 3):
        inj = DisfluencyInjector(DisfluencyConfig(tendency=0))
        out = "".join(inj.feed(text[i : i + size]) for i in range(0, len(text), size))
        out += inj.flush()
        assert "..." not in out, f"chunk size {size}: {out!r}"


# --------------------------------------------------------------------------- #
# Markup safety. Expressive mode puts tags in the stream; inserting a filler
# inside one corrupts it and the synthesiser then reads the tag aloud.
# --------------------------------------------------------------------------- #

TAGGED = (
    '<expr type="expression" label="neutral"/> So it is the main app, React '
    'and TypeScript mostly. <expr type="break" label="300ms"/> Sound like your thing?'
)
_TAGS = (
    '<expr type="expression" label="neutral"/>',
    '<expr type="break" label="300ms"/>',
)


def test_never_injects_inside_a_markup_tag():
    for trial in range(300):
        out = _run(TAGGED, tendency=1.0, seed=trial)
        for tag in re.findall(r"<[^>]*>", out):
            assert not re.search(r"\b(?:um|uh|er),", tag), tag
            assert "- " not in tag, tag


def test_tags_survive_byte_identical():
    for trial in range(200):
        out = _run(TAGGED, tendency=1.0, seed=trial)
        for tag in _TAGS:
            assert out.count(tag) == 1, f"{tag} mangled: {out}"


def test_tags_survive_being_split_across_stream_chunks():
    for size in (1, 2, 3, 5, 11):
        inj = DisfluencyInjector(DisfluencyConfig(tendency=1.0, seed=5))
        out = "".join(
            inj.feed(TAGGED[i : i + size]) for i in range(0, len(TAGGED), size)
        )
        out += inj.flush()
        for tag in _TAGS:
            assert out.count(tag) == 1, f"chunk {size}: {out}"


def test_tags_are_not_counted_as_words():
    """A tag counting as a word would distort the rate and the first-word skip."""
    plain = "So it is the main app, React and TypeScript mostly."
    tagged = f'<expr type="expression" label="calm"/> {plain}'
    a = DisfluencyInjector(DisfluencyConfig(tendency=1.0, seed=9))
    a.feed(plain)
    a.flush()
    b = DisfluencyInjector(DisfluencyConfig(tendency=1.0, seed=9))
    b.feed(tagged)
    b.flush()
    assert a.injected_count == b.injected_count


def test_repetition_is_a_partial_stem_not_a_whole_word():
    """A whole-word repeat sounds like the audio glitched and restarted."""
    for trial in range(300):
        for turn in TURNS + [TAGGED]:
            out = _run(turn, tendency=1.0, seed=trial)
            for stem, nxt in re.findall(r"(\w+)-\s+(\w+)", out):
                if nxt.lower().startswith(stem.lower()):
                    assert stem != nxt, f"whole-word repeat: {stem}- {nxt}"
                    assert len(stem) <= 3, f"stem too long: {stem}- {nxt}"


def test_full_stop_run_together_gets_a_space():
    """The "full stop pronounced as dot" bug: "clean.You'd" -> "clean dot You'd"."""
    assert sanitize_for_speech("fast and clean.You'd be working") == (
        "fast and clean. You'd be working"
    )
    assert sanitize_for_speech("TypeScript.Python too") == "TypeScript. Python too"


def test_space_fix_leaves_dotted_names_and_initialisms_alone():
    """"Node.js" is correctly read "Node dot js"; "U.S.A" must not be split."""
    assert sanitize_for_speech("we use Node.js here") == "we use Node.js here"
    assert sanitize_for_speech("based in the U.S.A today") == "based in the U.S.A today"


def test_never_hesitates_before_a_pronoun():
    """"Hi, am um, I speaking with Saif?" was produced before this rule."""
    bad = re.compile(r"\b(?:um|uh|er),\s+(?:I|you|we|they|he|she|my|your)\b")
    for trial in range(300):
        for turn in TURNS + ["Hi, am I speaking with Saif about the role today?"]:
            out = _run(turn, tendency=1.0, seed=trial)
            assert not bad.search(out), out
