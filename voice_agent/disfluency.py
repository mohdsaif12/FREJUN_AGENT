"""Deterministic disfluency injection, applied to text on its way to the TTS.

WHY THIS EXISTS, AND WHY THE PROMPT ALONE WAS NEVER GOING TO WORK

We spent several rounds asking the LLM to produce fillers and restarts, and it
kept under-delivering - one hesitation in twelve turns, zero restarts, and the
fillers it did produce were parked at the front of the turn. That is not a
prompting mistake on our part; it is a documented property of instruction-tuned
models. From "Prompts versus Rules: Auditing and Controlling Speech Naturalness
Behaviors in Voice User Simulators" (arXiv 2610.11015, Nov 2026):

  * "prompting for these behaviors is unreliable and produces speech inconsistent
    with the instructions, placed and distributed less naturally than the
    instruction implies"
  * Uninstructed instruction-tuned models emit "virtually zero fillers per 1,000
    words" - RLHF trains the disfluency out.
  * Prompted rates SATURATE. On gpt-4o-mini, repetitions reach only 2.96 per
    1,000 words at maximum prompt strength, against 47.06 under rule-based
    injection.
  * "longer restarts (self-initiated repairs) are completely absent from the
    outputs despite being listed in the instruction prompt" - exactly what we saw.
  * Prompted fillers cluster turn-initially: 67.3% on gpt-4o-mini, versus 11-15%
    under injection. Again exactly what we saw.
  * The same prompt yields rates differing 1.92x-2.27x between models, so a
    prompt "is not a portable rate setting".

So the rate and the placement are handled here, deterministically, where they can
actually be controlled. The prompt keeps the jobs it IS good at: turn length,
register, turn shape, and trailing off - things that change what is said rather
than how often a filler appears.

CALIBRATION

Human spontaneous speech runs about 6 disfluencies per 100 words (Fox Tree 1995).
Bortfeld et al. (2001) break that down per 100 words as roughly:
    fillers 2.56, repeats 1.47, restarts 1.94
Our probability per word boundary is `tendency * MAX_PROB_PER_WORD`, so with
MAX_PROB_PER_WORD = 0.2 a tendency of 0.3 gives ~0.06 injections per word - about
the human total rate. That is the default, and it is deliberately not higher.

WHAT THIS DOES NOT DO

It cannot produce a true multi-word self-repair ("it's about, well, it's mostly
the UI") - that needs phrase-level substitution, which the paper also flags as a
limitation. Word-level repetition ("I- I think") is the achievable proxy. Genuine
restarts and trail-offs stay the prompt's job.

Injected text goes ONLY to the speech synthesiser. It never enters the chat
context or the logged transcript, so the model is not conditioned on its own
injected disfluencies and the saved transcript stays clean.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass

logger = logging.getLogger("voice_agent.disfluency")

# Ceiling on per-word-boundary injection probability (paper's MAX_PROB_PER_WORD).
MAX_PROB_PER_WORD = 0.2

FILLERS = ("um,", "uh,", "um,", "uh,", "er,")

# Tokeniser: a markup tag, a run of whitespace, or a run of word characters.
# Tags must be matched as single units so nothing is ever inserted inside one.
_TOKEN_RE = re.compile(r"(<[^>]*>)|(\s+)|([^\s<]+)")

# Never inject around tokens where a stray "um" would corrupt meaning or break
# the listener's parse: anything with digits, emails, URLs, or currency.
_PROTECTED = re.compile(r"[\d@]|https?://|www\.|[$£€]")

# A repetition only sounds like hesitation on a content-ish word. Repeating
# "the the" is a stutter, not a thinking pause.
_NO_REPEAT = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "is",
        "are", "was", "were", "be", "it", "its", "as", "if", "so", "um", "uh",
    }
)

# Never hesitate immediately BEFORE one of these. People hesitate before the
# word they are choosing - a noun, a name, an adjective - not in the middle of a
# fixed phrase. Injecting before a particle or preposition splits a phrasal verb
# ("lines up" -> "lines um, up", "follow up" -> "follow um, up"), which no real
# speaker does and which immediately sounds wrong.
_NO_INJECT_BEFORE = frozenset(
    {
        # verb particles - the worst offenders
        "up", "down", "out", "off", "over", "back", "through", "along", "around",
        # prepositions and conjunctions
        "to", "for", "of", "in", "on", "at", "by", "with", "from", "into", "than",
        "and", "or", "but", "nor", "so", "if", "as", "that", "then", "because",
        # articles and auxiliaries
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "do",
        "does", "did", "has", "have", "had", "will", "would", "can", "could",
        "should", "it", "its", "there", "this", "these", "those",
        # pronouns. Hesitating before one splits the subject from its verb:
        # "Hi, am um, I speaking with Saif?" was produced by exactly this.
        "i", "you", "we", "they", "he", "she", "me", "us", "him", "her", "them",
        "your", "my", "our", "their", "his",
    }
)


# Punctuation that a TTS reads out loud instead of treating as prosody. An
# ellipsis becomes "dot dot dot" and a dash can become "dash"; both are audible
# artefacts rather than pauses. We ask the model for trailing-off speech, so this
# punctuation WILL appear and has to be normalised before synthesis.
# A comma gives the pause we actually wanted, silently.
_SPEECH_SAFE_SUBSTITUTIONS = (
    (re.compile(r"\s*\.\.\.+"), ","),          # ascii ellipsis
    (re.compile(r"\s*…"), ","),           # … U+2026
    (re.compile(r"\s*[—–]\s*"), ", "),  # em dash, en dash
    (re.compile(r"[‘’]"), "'"),      # smart quotes
    (re.compile(r"[“”]"), '"'),
    # a comma we just introduced can collide with existing punctuation
    (re.compile(r",\s*([,.!?])"), r"\1"),
    (re.compile(r",{2,}"), ","),
    # a replaced ellipsis can leave "from,how" with no space to breathe on
    (re.compile(r",(?=[A-Za-z])"), ", "),
    # THE "FULL STOP READ AS DOT" BUG.
    # LLMs sometimes run two sentences together with no space ("clean.You'd").
    # A TTS reads that as a filename or domain, so the period is pronounced
    # "dot" - "clean dot You'd". It showed up on the second turn of every call,
    # because that is the first turn long enough to contain two sentences.
    # Only split when the next letter is uppercase, so "Node.js" (correctly read
    # "Node dot js") is left alone; and not after a single capital, so an
    # initialism like "U.S.A" is not torn apart.
    (re.compile(r"(?<![A-Z])([.!?])(?=[A-Z])"), r"\1 "),
    (re.compile(r"[ \t]{2,}"), " "),
    # NOTE: deliberately no "strip trailing comma" rule here. Sanitising runs
    # per word, so "app," at a clause boundary would lose its comma and the
    # sentence would lose its phrasing.
)


def sanitize_for_speech(text: str) -> str:
    """Remove punctuation a synthesiser would pronounce literally.

    Applied to every turn regardless of whether disfluency injection is on,
    because the cause is the model's own output, not the injector.
    """
    for pattern, replacement in _SPEECH_SAFE_SUBSTITUTIONS:
        text = pattern.sub(replacement, text)
    return text


@dataclass
class DisfluencyConfig:
    """Rates and mix. `tendency` 0 disables injection entirely."""

    tendency: float = 0.5
    p_filler: float = 0.6
    p_repeat: float = 0.4

    # Do not inject before the Nth word of a turn. The LLM already front-loads
    # its own fillers, and the research shows natural fillers are mostly
    # mid-utterance, so we add ours away from the opening.
    skip_first_words: int = 3

    # Minimum words between two injections, so they never bunch up.
    min_gap_words: int = 6

    seed: int | None = None


class DisfluencyInjector:
    """Streaming word-level injector.

    Fed text chunks as they arrive from the LLM and emits chunks with fillers and
    repetitions inserted at word boundaries. Operates with one word of lookahead,
    since a repetition needs the word it is about to repeat.
    """

    def __init__(self, config: DisfluencyConfig | None = None) -> None:
        self.cfg = config or DisfluencyConfig()
        self._rng = random.Random(self.cfg.seed)
        self._word_index = 0
        # Start "ready": the minimum gap exists to stop injections bunching
        # together, and must not also suppress the first eligible word of a turn.
        # Turns here are short (two sentences), so leaving this at zero made the
        # realised rate collapse to about a quarter of the target.
        self._words_since_injection = self.cfg.min_gap_words
        self._injected = 0
        # Unfinished trailing word held between streamed chunks.
        self._tail = ""

    @property
    def injected_count(self) -> int:
        return self._injected

    def _should_inject(self, word: str) -> bool:
        if self.cfg.tendency <= 0:
            return False
        if self._word_index < self.cfg.skip_first_words:
            return False
        if self._words_since_injection < self.cfg.min_gap_words:
            return False
        if _PROTECTED.search(word):
            return False
        if word.strip(".,!?;:\"')(").lower() in _NO_INJECT_BEFORE:
            return False
        probability = min(1.0, self.cfg.tendency) * MAX_PROB_PER_WORD
        return self._rng.random() < probability

    def _render(self, word: str) -> str:
        """Return the text to emit in place of `word` (filler before, or repeat)."""
        total = self.cfg.p_filler + self.cfg.p_repeat
        roll = self._rng.random() * (total if total > 0 else 1.0)

        if roll < self.cfg.p_filler:
            return f"{self._rng.choice(FILLERS)} {word}"

        bare = word.strip(".,!?;:\"')(")
        # Only stutter a plain word of moderate length. Repeating a whole word
        # ("working- working") does not read as hesitation - it sounds like the
        # audio glitched and restarted, which is exactly how it was heard in
        # testing. A clipped PARTIAL first attempt is what people actually do.
        if (
            bare.lower() in _NO_REPEAT
            or len(bare) < 5
            or len(bare) > 9
            or "-" in bare
            or not bare.isalpha()
        ):
            # Fall back to a filler rather than producing "the the".
            return f"{self._rng.choice(FILLERS)} {word}"

        # "wor- working" - a false start, abandoned and immediately retried.
        stem = bare[:3]
        return f"{stem}- {word}"

    def _emit_word(self, word: str) -> str:
        # Sanitise here rather than on the raw chunk: a "..." can be split across
        # streamed chunks, and by this point the word is whole.
        word = sanitize_for_speech(word)
        if not word:
            return ""
        self._word_index += 1
        self._words_since_injection += 1
        if self._should_inject(word):
            self._words_since_injection = 0
            self._injected += 1
            return self._render(word)
        return word

    def feed(self, chunk: str) -> str:
        """Transform one streamed chunk.

        Two things make this fiddly, and both caused real bugs:

        1. The LLM streams tokens, not words, so a chunk routinely ends mid-word
           ("cust" then "omer-facing"). A word is only decided once the
           whitespace terminating it has arrived; until then it waits in `_tail`.

        2. In expressive mode the stream contains markup such as
           ``<expr type="expression" label="neutral"/>``. Whitespace-splitting
           turns that into three "words", and injecting between them corrupts the
           tag - the synthesiser then reads the tag aloud, punctuation included.
           Tags are therefore matched atomically, never injected into, and never
           counted as words.
        """
        if not chunk:
            return chunk

        buffered = self._tail + chunk
        self._tail = ""

        # Decide what to hold back. Two distinct cases, and getting the second
        # wrong silently dropped the "<" of a tag: a plain `\S+$` can cut INSIDE
        # a complete tag (grabbing `label="neutral"/>`), leaving an orphan "<"
        # that matches no token and vanishes.
        unterminated = re.search(r"<[^>]*$", buffered)
        if unterminated:
            # A tag that has not closed yet - wait for its ">".
            self._tail = unterminated.group(0)
            buffered = buffered[: unterminated.start()]
        else:
            # An unfinished word. Excluding ">" keeps this from biting into a
            # tag that ends the buffer.
            match = re.search(r"[^\s>]+$", buffered)
            if match:
                self._tail = match.group(0)
                buffered = buffered[: match.start()]

        if not buffered:
            return ""

        out: list[str] = []
        for tag, space, word in _TOKEN_RE.findall(buffered):
            if tag:
                # Markup passes through untouched and is not a word.
                out.append(tag)
            elif space:
                out.append(space)
            elif word:
                out.append(self._emit_word(word))
        return "".join(out)

    def flush(self) -> str:
        """Emit the final held-back word at end of stream."""
        if not self._tail:
            return ""
        word, self._tail = self._tail, ""
        return self._emit_word(word)


def config_from_env(getenv) -> DisfluencyConfig:
    """Build config from environment, tolerating absent values."""

    def _f(name: str, default: float) -> float:
        try:
            return float(getenv(name, default))
        except (TypeError, ValueError):
            return default

    def _i(name: str, default: int) -> int:
        try:
            return int(getenv(name, default))
        except (TypeError, ValueError):
            return default

    seed_raw = getenv("DISFLUENCY_SEED", "") or ""
    return DisfluencyConfig(
        tendency=_f("DISFLUENCY_TENDENCY", 0.5),
        p_filler=_f("DISFLUENCY_P_FILLER", 0.6),
        p_repeat=_f("DISFLUENCY_P_REPEAT", 0.4),
        skip_first_words=_i("DISFLUENCY_SKIP_FIRST_WORDS", 3),
        min_gap_words=_i("DISFLUENCY_MIN_GAP_WORDS", 6),
        seed=int(seed_raw) if seed_raw.strip().isdigit() else None,
    )
