import asyncio
from datetime import date
from chains.preprocessor import preprocess_transcript
from chains.extractor import extract_meeting_info
from chains.analyst import analyze_meeting
from chains.writer import write_brief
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

    for path, title, d in MEETINGS[:3]:
        await process_and_save(path, title, d)

    path, title, d = MEETINGS[3]
    meeting_id, extraction = await process_and_save(path, title, d)

    decisions_text = [dec.content for dec in extraction.decisions]
    past_context = await retrieve_related_context(decisions_text, exclude_meeting_id=meeting_id)
    past_sentiment = await get_sentiment_history(exclude_meeting_id=meeting_id)

    analysis = await analyze_meeting(
        decisions_text, past_context,
        current_sentiment=extraction.sentiment_signals,
        past_sentiment=past_sentiment
    )

    result = await write_brief(
        title=title, date=str(d),
        decisions=extraction.decisions,
        action_items=extraction.action_items,
        open_questions=extraction.open_questions,
        contradictions=analysis.contradictions,
        recurring_themes=analysis.recurring_themes,
        risk_flags=analysis.risk_flags
    )

    print(result["brief"])
    print(f"\n---\nTokens: {result['input_tokens']} in / {result['output_tokens']} out")

asyncio.run(main())