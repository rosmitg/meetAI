markdown
# MeetAI

A system that transforms meeting transcripts into organisational memory —
not just summarizing one meeting, but reasoning across meetings over time to
catch contradicted decisions and escalating risk patterns that no single-meeting
summary tool can see.

## The Problem

Transcription is solved. Zoom, Otter, and Fireflies all summarize a meeting well.
None of them remember. Nobody notices when this week's decision quietly reverses
one from a month ago, or when the same person has raised the same concern for
the third consecutive week with no resolution — because that requires comparing
across meetings, not summarizing within one.

## What It Does

Given a raw, messy meeting transcript (filler words, self-corrections, tangents —
built and tested against realistic voice-to-text-style input, not clean scripted
text), the system:

1. Cleans the transcript while guaranteeing no content is silently lost
2. Extracts structured decisions, action items, open questions, and sentiment
   signals (direct quotes where someone expresses stress or frustration)
3. Searches past meetings for semantically related decisions and sentiment history
4. Reasons about contradictions with past decisions, recurring unresolved themes,
   and risk patterns (e.g. one person's stress escalating across weeks)
5. Writes a clean, scannable brief with high-severity risks impossible to miss

## Architecture

Documents, sentences, and pixels are cheap. Autonomy is not — most of this
pipeline is deliberately deterministic. Only two components make real runtime
decisions; everything else is a fixed-sequence chain.

RAW TRANSCRIPT
|
v
[chain] preprocessor -- cleans noise, guardrails against content loss
|
v
[chain] extractor -- decisions, action items, questions, sentiment
|
+--> save to Postgres/pgvector (decisions + sentiment embedded)
|
v
[agent] memory -- searches past decisions, retries broader query
if initial search returns nothing relevant
|
v
[chain] analyst -- contradictions, recurring themes, risk flags
|
v
[chain] writer -- final human-readable brief
|
v
[agent] supervisor -- orchestrates all of the above, enforces
step/cost budgets, isolates failures per stage


**Why only two agents, not five:** an agent is something that branches on a
runtime decision. Preprocessing, extraction, analysis, and writing are all
fixed input-to-output transformations with no branching — calling them
"agents" would add unnecessary complexity (loop protection, retry budgets)
for zero benefit. Memory retrieval genuinely branches (search, evaluate
result quality, reformulate and retry if needed). Supervisor genuinely
orchestrates and makes failure-handling decisions. Everything else is a
chain, and that distinction is intentional, not an oversight.

## Tech Stack

| Component | Tool | Why |
|---|---|---|
| LLM | Claude Haiku | Cheap enough for this to run continuously |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Local, no API cost per embed |
| Vector store | pgvector on Neon Postgres | Semantic search over decisions/sentiment |
| Orchestration | Custom supervisor (not a framework) | Full control over budgets and failure isolation |

## Results

Tested end to end against 4 synthetic weekly meeting transcripts (fictional
company, realistic messy conversational style — self-corrections, tangents,
jokes, interruptions) with two patterns deliberately designed into the data:
a decision reversal and an escalating personal stress signal.

- Correctly detected the designed contradiction (a "build in-house" decision
  reversed a month later) with citation of both decisions and dates
- Correctly flagged an escalating burnout risk as HIGH severity, tracing the
  exact quotes across three consecutive meetings that showed the escalation
- Also surfaced two risk patterns not explicitly designed into the data
  (single point of failure on delivery, an unresolved trust concern shipping
  to production) — reasoned from evidence, not hallucinated
- Full pipeline: ~25-35s and ~$0.01 per meeting processed (6 sequential LLM/DB
  stages, no parallelization yet)

## Real Bugs Found During Development

Worth documenting honestly rather than presenting this as clean from the start:

- **Self-match pollution**: memory retrieval initially searched against the
  database *before* excluding the meeting currently being processed, meaning
  a meeting could "find" its own decisions as if they were historical context.
  Fixed by requiring an explicit `exclude_meeting_id` on every retrieval call.
- **Sentiment blindness**: the analyst originally only ever saw structured
  decisions, never raw emotional signal — meaning the clearest risk in the
  test data (explicit burnout language) was invisible to it. Fixed by adding
  a dedicated sentiment extraction step and a separate, non-vector chronological
  retrieval path for it (decisions need *similar meaning*, sentiment needs
  *everything, in order* — different retrieval problems, different tools).

## Known Limitations

**Memory retrieval and analysis don't scale linearly with meeting history depth.**

Currently, `memory_retrieval` searches across every past decision ever stored,
with no time-decay or recency weighting, and `analyze` receives all matched
context uncapped. At 4 meetings of history this is fast (under 2s) and cheap.
Projected at 50+ meetings (roughly a year of weekly syncs), two things would
degrade:

- Vector search itself stays fast (HNSW indexing handles this), but the
  analyst's prompt grows with however much context gets matched, meaning
  more input tokens and slower/costlier `analyze` calls the longer the
  project has been running.
- No mechanism currently caps or prioritizes *recent* history over *old*
  history — a decision from month 1 and a decision from month 11 are
  weighted purely by semantic similarity, not recency.

**The fix, not yet built:** recency-aware retrieval (weight or filter by
meeting date, not just similarity) and a hard cap on total context tokens
passed into `analyze`, regardless of how many matches are found. Not
implemented because building this against 4 synthetic meetings, with no
real usage data on actual match distribution at scale, would be guessing
at the right thresholds rather than measuring them.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY and DATABASE_URL
```

Run the full pipeline against sample data:

```bash
python -m tests.test_supervisor
```

## Project Structure

meetAI/
├── chains/ fixed-sequence LLM transformations
│ ├── preprocessor.py
│ ├── extractor.py
│ ├── analyst.py
│ └── writer.py
├── agents/ components with real runtime decisions
│ ├── memory.py
│ └── supervisor.py
├── database/ connection, storage, embeddings
├── data/ sample meeting transcripts for testing
└── tests/ end-to-end integration tests