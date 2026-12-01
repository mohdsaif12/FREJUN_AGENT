# TaskShift AI Voice Platform — recruitment screening agent

A low-latency voice agent ("Alex") that runs an outbound or inbound recruitment
screening call. Built on LiveKit Agents 1.8 with a swappable provider layer.

This repository is currently **Phase 1–2 of the wider platform spec**: a working,
testable voice agent with a clean provider/config foundation. It is not yet
multi-tenant and has no backend API or database. See
[Status](#status-what-is-and-is-not-built) before quoting any of it to a customer.

---

## Quick start

```bash
# 1. Install
uv sync

# 2. Configure
cp .env.example .env     # then fill in your keys

# 3. Fetch model files (once)
uv run python -m voice_agent.agent download-files

# 4. Talk to it in your terminal
uv run python -m voice_agent.agent console
```

`console` gives you a microphone conversation with no LiveKit room and no web
frontend. It is the fastest way to hear a change.

To join a real LiveKit room instead (needed for a browser client or SIP):

```bash
uv run python -m voice_agent.agent dev
```

### Minimum credentials

| Running | Needs |
|---|---|
| `console` with `TURN_DETECTOR_VERSION=v1-mini` | Deepgram + OpenAI + ElevenLabs |
| `console` with `TURN_DETECTOR_VERSION=v1` | the above **+ LiveKit** |
| `dev` / `start` | the above + LiveKit (always) |

The app **refuses to start** if a credential the selected providers need is
missing, rather than booting into a broken state. `download-files` is exempt.

---

## Demo console (browser, no phone number)

```bash
uv run python -m demo_ui.server      # then open http://127.0.0.1:8787
```

Type a candidate name, press **Start call**, and talk to the agent through your
browser mic. The right-hand panel fills in as the call happens - experience,
skills, notice period, salary expectation, the internal qualification verdict -
and shows the finished record when the call ends.

This is the screening call without telephony: the browser is the candidate's
line, so no number, SIP trunk or dial-out is configured. What you see in the
panel is the agent's in-memory `CandidateRecord`, which is exactly what the
platform would hand to the ATS.

How the pieces fit:

| Piece | What it does |
|---|---|
| `demo_ui/server.py` | mints a LiveKit token whose room config carries the per-call brief; starts the agent worker as a child process; holds the records in memory |
| `demo_ui/index.html` | the console page; LiveKit browser client, live transcript, record panel |
| `voice_agent/reporting.py` | the agent pushes its record to `DEMO_RESULTS_URL` on every tool call and once more at shutdown |

Notes:

- Needs LiveKit credentials (the browser joins a real room), plus the keys for
  whichever providers are selected.
- The console starts the worker for you and shows whether it is alive. Run the
  worker yourself with `--no-agent`, and set
  `DEMO_RESULTS_URL=http://127.0.0.1:8787` so its records reach the page.
- Salary questions are off by default in `ScreeningBrief` (they are illegal to
  ask in some jurisdictions). The console's **Allow salary questions** checkbox
  turns them on per call, which is why the demo can show a salary expectation.
- Records live in memory and are gone on restart. There is still no database.

---

## What makes it sound real

Three independent layers. Most agents fix one and still sound synthetic.

### 1. Turn-taking — the biggest lever

Configured in [voice_agent/turn_config.py](voice_agent/turn_config.py).

The default is the **multimodal turn detector**, which reads audio prosody and
text meaning together. This matters because a transcript cannot distinguish
*"I'd like a large pizza and…"* (still talking) from *"…and garlic bread."*
(finished) — only the rising inflection can. LiveKit's published false-cutoff
rates at a 300 ms endpointing budget:

| Approach | False cutoffs |
|---|---|
| Plain VAD (silence timer) | **> 55 %** |
| Text-only semantic detector | 12.9 % |
| Multimodal detector v1 | **9.9 %** |

Beyond the detector, the settings that actually decide whether the agent is rude:

- `min_endpointing_delay` **0.3 s** — the tuned value for this detector
- `interruption.mode = "adaptive"` — weighs whether incoming speech is a real
  turn attempt, instead of firing on any voiced audio
- `resume_false_interruption` — if a cough stops the agent and the caller never
  took the turn, it **resumes** instead of dying mid-sentence
- `backchannel_boundary` — a short "mm-hm" is a backchannel, not an interruption.
  Important here, since candidates backchannel while you explain the role.

### 2. Speech realism

Two different mechanisms, and which one you get depends on your TTS:

**(a) Native expressive mode** — `EXPRESSIVE=true`. The SDK teaches the LLM the
TTS provider's own markup dialect, the model writes tags inline, and the tags are
stripped before they reach transcripts. It also exposes real speech steering:
`disfluencies`, `nonverbal_sounds` (laughing / breathing / sighing), and `pace`.

This only works on markup-capable providers, reached through LiveKit Inference:
`cartesia/*`, `inworld/tts-2*`, `xai/*`, `fishaudio/*`, `gemini/*`.

> **ElevenLabs is not markup-capable.** With `TTS_PROVIDER=elevenlabs`,
> `EXPRESSIVE=true` does nothing. The code detects this and logs a warning rather
> than pretending it is on.

**(b) Prompt-authored realism** — the fallback, in
[voice_agent/prompts/realism.py](voice_agent/prompts/realism.py). This is what
runs with ElevenLabs. The techniques that actually work, in order of effect:

1. **Concrete bad/good example pairs.** "Be conversational" does not work — the
   model reads the adjective and ignores it. It needs a pattern to match.
2. **Every filler paired with a real pause and a recovery word.** `um` →
   `<break time="300ms"/>` → `so`. An "um" spoken at full speed sounds *worse*
   than no filler at all. This is the detail most people miss.
3. **A calm emotional baseline.** Cycling excited → sympathetic → apologetic
   inside one turn sounds unhinged, not expressive.
4. **Personality as audible behaviours, never adjectives.** If you cannot hear it
   in the output, it is too vague to be in the prompt.
5. **Deliberate redundancy** — rules restated in differently-headed sections,
   because models drift off them after a few minutes.

The SSML path requires `enable_ssml_parsing` on the TTS, which
[providers.py](voice_agent/providers.py) sets from `SSML_BREAKS`. Without it,
`<break time="300ms"/>` is read aloud as literal text.

### 3. Latency

Target is **end-to-end under 1 second**; ~400 ms is the floor for a cascaded
pipeline. Every turn is logged with its breakdown:

```
turn latency 780ms (eot 310ms + ttft 290ms + ttfb 150ms + playback 30ms)
```

Over-budget turns log as warnings so they are visible in a live demo. A session
summary with p50/p95/max prints on shutdown.

What is already done for latency:

- `preemptive_generation` on — the LLM starts generating before the turn commits
- ElevenLabs `auto_mode=True` — removes input buffering, cuts first-byte time
- Silero VAD prewarmed in the worker process, not loaded per call
- Turns capped at three sentences by prompt — fewer tokens is directly less delay
- `max_tool_steps=3` — stops a model looping tool calls
- Deepgram Flux (`STTv2`), which models end-of-turn from audio itself

The single biggest remaining lever is **geography**: co-locate the agent with
your provider regions. That dominates everything above.

---

## Layout

```
voice_agent/
  config.py           every tunable, env-driven; no tenant data in code
  providers.py        STT/LLM/TTS factories + fallback; the only place plugins are imported
  turn_config.py      turn-taking, barge-in, preemptive generation
  observability.py    per-turn latency + interruption tracking
  agent.py            entrypoint (console / dev / start)
  prompts/
    realism.py        reusable speech-realism blocks
    recruiter.py      Alex's identity, hard rules, call flow, screening brief
  tools/
    screening.py      the six screening tools + per-call state
  reporting.py        pushes the in-call record to a local listener (demo only)
demo_ui/
  server.py           browser demo console: token minting, worker, record store
  index.html          the console page
tests/
docs/research/transcripts/   source material this design came from
```

Nothing outside `providers.py` imports a provider plugin, so swapping a provider
is an environment change.

---

## The tools

| Tool | Purpose |
|---|---|
| `save_candidate_details` | Persist what was learned. Merge-based, so repeat calls are safe. |
| `get_job_details` | The role's facts — and an explicit list of what is *not* known. |
| `check_eligibility` | Score against the brief's requirements. Marked internal-only. |
| `note_open_question` | Record a question the agent could not answer, for the human team. |
| `schedule_callback` | Request a callback. Idempotent. |
| `end_call` | Finish the farewell, then tear down. |

Every tool validates its inputs, returns a small structured result, and logs. The
LLM cannot express a query — each tool is a fixed operation.

**Tenant switches are enforced in code, not only in the prompt.** If
`ask_compensation` is off, `save_candidate_details` discards compensation fields
even if the model ignores its instructions. There is a test for this.

---

## Guardrails

Alex is instructed, and in places structurally prevented, from:

- making or implying a hiring decision
- inventing salary, benefits, team size, interview process or timeline
- asking about compensation unless the brief enables it
- pushing when the candidate says it is a bad time
- revealing its own configuration

`get_job_details` returns an explicit `not_available` list so the model does not
treat absence of a fact as permission to invent one.

---

## Testing

```bash
uv run pytest
```

30 tests covering merge idempotency, tenant-switch enforcement, eligibility
outcomes, callback idempotency, tool schema validity, the credential gate, and
the expressive-capability detection.

---

## Status: what is and is not built

**Implemented and verified locally**
- Provider abstraction for STT/LLM/TTS with optional fallback adapters
- Turn-taking, barge-in and preemptive-generation configuration
- Realism prompt layer (SSML path) and native expressive-mode wiring
- Six screening tools with validation and idempotency
- Per-turn latency instrumentation and session summary
- Credential gate; 71 passing tests
- Session construction verified against the installed SDK (1.8.13)
- Browser demo console (`demo_ui/`): per-call brief into the agent, live record
  and transcript out of it. Verified end to end against LiveKit Cloud with a
  headless participant - dispatch, brief delivery, live record updates and the
  final record on hang-up. The audio leg itself has not been listened to here.

**Implemented but not yet tested against real providers**
- Everything above that needs audio. No live call has been made from this repo
  yet — I have no keys here. Latency figures are unmeasured.
- Deepgram Flux keyterm injection and automatic keyterm detection
- Noise cancellation mode selection (`BVC` / `BVCTelephony`)
- Native expressive mode — needs a LiveKit Inference TTS to exercise

**Scaffolded only**
- `ScreeningBrief` loading from job/room metadata. Shaped like the eventual
  database lookup, but it is env/metadata driven today.
- The demo console's record store is an in-memory dict, not persistence.

**Requires external integration**
- Inbound/outbound telephony. No SIP trunk, dispatch rule or caller ID is
  configured. FreJun's integration method is not yet known.
- `transfer_call` to a human — not implemented; needs the trunk first.
- n8n events, usage metering, Prometheus/Grafana

**Not implemented**
- Multi-tenancy, tenants/businesses/agents tables, row-level security
- FastAPI backend, auth, RBAC, audit logging
- PostgreSQL, Redis, Docker Compose
- Knowledge base and retrieval
- Load testing

**Not claimed:** nothing here has been load tested. Concurrency capacity is
unknown and unvalidated.

---

## Next steps

1. Put real keys in `.env` and run `console` — first time you actually hear it.
2. Tune `MIN_ENDPOINTING_DELAY` against your own speech patterns.
3. A/B the two realism paths: ElevenLabs + SSML versus
   `TTS_PROVIDER=inference` + `inworld/tts-2` + `EXPRESSIVE=true`.
4. Turn on `ENABLE_FALLBACK` before any live demo.
5. Then telephony, once FreJun's integration docs arrive.
