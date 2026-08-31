import asyncio
from datetime import date
from chains.preprocessor import preprocess_transcript
from chains.extractor import extract_meeting_info
from chains.analyst import analyze_meeting
from agents.memory import retrieve_related_context
from database.meetings import save_meeting, get_sentiment_history
from database.connection import get_pool

MEETINGS = [
    ("data/sample_meetings/meeting_1.txt", "Week 1", date(2026, 5, 5)),
    ("data/sample_meetings/meeting_2.txt", "Week 2", date(2026, 5, 12)),
    ("data/sample_meetings/meeting_3.txt", "Week 3", date(2026, 5, 19)),
    ("data/sample_meetings/meeting_4.txt", "Week 4", date(2026, 5, 26)),
]

async def process_and_save(path, title, meeting_date):
    with open(path) as f:
        raw = f.read()
    pre = await preprocess_transcript(raw)
    extraction = await extract_meeting_info(pre.cleaned_transcript)
    brief = "\n".join([d.content for d in extraction.decisions])
    meeting_id = await save_meeting(
        title=f"Fernback AI Weekly Sync - {title}",
        date=meeting_date, transcript=raw, brief=brief,
        extraction_result=extraction
    )
    return meeting_id, extraction

async def reset_db():
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute('TRUNCATE decisions, action_items, sentiment_signals, meetings CASCADE')

async def main():
    await reset_db()
    print("Database reset")

    for path, title, d in MEETINGS[:3]:
        mid, ext = await process_and_save(path, title, d)
        print(f"Saved: {title} -> {mid} ({len(ext.sentiment_signals)} sentiment signals)")

    path, title, d = MEETINGS[3]
    meeting_id, extraction = await process_and_save(path, title, d)
    print(f"Saved: {title} -> {meeting_id} ({len(extraction.sentiment_signals)} sentiment signals)")

    print("\nWEEK 4 SENTIMENT SIGNALS:")
    for s in extraction.sentiment_signals:
        print(f"  {s.speaker} ({s.intensity}): \"{s.quote}\"")

    decisions_text = [dec.content for dec in extraction.decisions]
    past_context = await retrieve_related_context(decisions_text, exclude_meeting_id=meeting_id)

    past_sentiment = await get_sentiment_history(exclude_meeting_id=meeting_id)
    print(f"\nPAST SENTIMENT HISTORY ({len(past_sentiment)} signals):")
    for s in past_sentiment:
        print(f"  {s['speaker']} on {s['date']} ({s['intensity']}): \"{s['quote']}\"")

    analysis = await analyze_meeting(
        decisions_text, past_context,
        current_sentiment=extraction.sentiment_signals,
        past_sentiment=past_sentiment
    )

    print("\n" + "=" * 50)
    print("CONTRADICTIONS:")
    for c in analysis.contradictions:
        print(f"  - {c}")
    print("\nRECURRING THEMES:")
    for t in analysis.recurring_themes:
        print(f"  - {t}")
    print("\nRISK FLAGS:")
    for r in analysis.risk_flags:
        print(f"  [{r.severity.upper()}] {r.description}")

asyncio.run(main())