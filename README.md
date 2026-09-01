# meetAI

A system that transforms meeting transcripts into organisational memory — not summarizing one meeting, but reasoning across meetings over time to catch contradicted decisions and escalating risk patterns that no single-meeting tool can see.

## The Problem

Transcription is solved. Zoom, Otter, and Fireflies summarize a meeting fine. None of them remember.

Nobody notices when this week's decision quietly reverses one from a month ago, or when the same person has raised the same concern for the third consecutive week with no resolution — because that requires comparing across meetings, not summarizing within one.

## What It Does

Given a raw messy transcript — filler words, self-corrections, tangents, the kind of thing real voice-to-text produces — the system:

1. Cleans the transcript while guaranteeing no content is silently lost
2. Extracts structured decisions, action items, open questions, and sentiment signals (direct quotes where someone expresses stress or frustration, with intensity rating)
3. Searches past meetings semantically for related decisions and full sentiment history
4. Reasons about contradictions with past decisions, recurring unresolved themes, and risk patterns
5. Writes a clean scannable brief with high-severity risks impossible to miss

## Real Output on Test Data

Four weeks of synthetic weekly meetings (fictional company, realistic messy conversational style — self-corrections, interruptions, jokes, tangents). Two patterns deliberately designed in: a decision reversal and an escalating personal stress signal.

The system caught both, plus two additional risk patterns not scripted in:

```
[HIGH] James's burnout escalating without remediation
- Week 2: "stretched thin" (medium frustration)
- Week 3: "third week in a row juggling multiple things" (medium frustration)
- Week 4: "burnt out honestly" (explicit burnout statement)
- Same root issue flagged 3+ weeks with zero resource allocation or visible path to resolution

[HIGH] Single point of failure on core feature
- James is only engineer touching AI work end-to-end
- Combined with escalating burnout and tabled vendor evaluation, creates critical dependency risk
- No backup ownership identified

[MEDIUM] Auto-approval safety mechanism effectiveness at risk
- James flagged users may not actually review suggestions
- Feature ships to pilots with this unresolved
```

Per-meeting cost: ~$0.009 average. Per-meeting latency: ~30s average (6 sequential LLM and DB stages, no parallelization).

## Architecture

Most of this pipeline is deliberately deterministic. Only two components make real runtime decisions.

```
RAW TRANSCRIPT
      |
      v
[chain] preprocessor    cleans noise, content-preservation guardrail
      |
      v
[chain] extractor       decisions, action items, questions, sentiment signals
      |
      +--> save to Postgres + pgvector (decisions and sentiment embedded separately)
      |
      v
[agent] memory          searches past decisions semantically, retries with
                        broader query if initial search returns nothing relevant
      |
      v
[chain] analyst         contradictions, recurring themes, risk flags
      |
      v
[chain] writer          final human-readable brief in markdown
      |
      v
[agent] supervisor      orchestrates all stages, enforces step and cost budgets,
                        isolates failures per stage, tracks per-stage latency and cost
```

**Why two agents not five:** an agent is something that branches on a runtime decision. Preprocessing, extraction, analysis, and writing are all fixed input-to-output transformations — calling them agents adds complexity with no benefit. Memory retrieval genuinely branches (search, evaluate quality, reformulate and retry). Supervisor genuinely orchestrates and makes failure-handling decisions. That distinction is intentional.

**Why decisions and sentiment use different retrieval strategies:** decisions need *similar meaning* (semantic search, embeddings, similarity threshold). Sentiment needs *everything in order* for a person (plain SQL, chronological). Different problems, different tools — not everything needs a vector search.

## Real Bugs Found and Fixed

Worth documenting rather than presenting this as clean from the start.

**Self-match pollution:** memory retrieval initially searched the database before excluding the current meeting, meaning a meeting found its own decisions as if they were historical context. Fixed by requiring explicit `exclude_meeting_id` on every retrieval call.

**Sentiment blindness:** the analyst originally only received structured decisions, never raw emotional signal — meaning the clearest risk in the test data (explicit burnout language) was invisible to it. Fixed by adding dedicated sentiment extraction and a separate chronological retrieval path. Not a prompt tweak — a structural fix.

**Retrieval query source:** initial version used vague `topics_discussed` labels as search queries. Changed to use the actual decision text as queries — more precise semantic match, fewer false positives.

## Known Limitations

**Memory retrieval and analysis do not scale linearly with meeting history depth.**

At 4 meetings: memory retrieval runs under 2 seconds, analyst prompt is small and cheap. Projected at 50+ meetings (roughly a year of weekly syncs):

- Vector search stays fast (HNSW indexing handles this) but the analyst prompt grows with however much context gets matched — more input tokens, slower and costlier analyze calls the longer the project runs
- No recency weighting — a decision from month 1 and a decision from month 11 are ranked purely by semantic similarity, not by how recent they are

**The fix, not yet built:** recency-aware retrieval (weight or filter results by meeting date alongside similarity score) and a hard cap on total context tokens passed into analyze regardless of how many matches are found. Not implemented because building this against 4 synthetic meetings with no real load data would be guessing at thresholds rather than measuring them.

## Tech Stack

| Component | Tool |
|---|---|
| LLM | Claude Haiku (claude-haiku-4-5-20251001) |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 (local, no API cost) |
| Vector store | pgvector on Neon Postgres |
| Database | asyncpg connection pool |
| Validation | Pydantic v2 |
| Language | Python 3.11 |

## Setup

```bash
git clone https://github.com/rosmitg/meetAI
cd meetAI
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# fill in ANTHROPIC_API_KEY and DATABASE_URL
```

Run the full pipeline against sample data:

```bash
python -m tests.test_supervisor
```

## Project Structure

```
meetAI/
├── agents/
│   ├── supervisor.py     orchestrates pipeline, step and cost budgets, per-stage error handling
│   └── memory.py         semantic search over past decisions, retry logic on sparse results
├── chains/
│   ├── preprocessor.py   cleans transcript, content-preservation guardrail, compression ratio check
│   ├── extractor.py      decisions, action items, open questions, sentiment signals
│   ├── analyst.py        contradictions, recurring themes, risk flags
│   └── writer.py         final human-readable brief
├── database/
│   ├── connection.py     asyncpg connection pool
│   ├── meetings.py       save_meeting, get_all_meetings, get_sentiment_history
│   └── embeddings.py     sentence-transformers, cached globally
├── data/
│   └── sample_meetings/  4 realistic messy transcripts (Fernback AI, 4-week arc)
└── tests/
    └── test_supervisor.py  end-to-end integration test, all 4 meetings
```

## Environment Variables

```
ANTHROPIC_API_KEY=
DATABASE_URL=           postgres connection string with pgvector enabled
CLASSIFIER_MODEL=       claude-haiku-4-5-20251001
EMBEDDING_MODEL=        all-MiniLM-L6-v2
MAX_STEPS=              8
MAX_COST=               0.10
```
