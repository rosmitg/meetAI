import asyncio
from chains.preprocessor import preprocess_transcript
from chains.extractor import extract_meeting_info
from database.meetings import save_meeting, get_all_meetings
from datetime import date

async def test():
    with open("data/sample_meetings/meeting_1.txt") as f:
        raw = f.read()

    pre = await preprocess_transcript(raw)
    extraction = await extract_meeting_info(pre.cleaned_transcript)

    brief = "\n".join([d.content for d in extraction.decisions])

    meeting_id = await save_meeting(
        title="Fernback AI Weekly Sync - Week 1",
        date=date(2026, 5, 5),
        transcript=raw,
        brief=brief,
        extraction_result=extraction
    )

    print(f"Saved meeting: {meeting_id}")

    meetings = await get_all_meetings()
    print(f"\nMeetings in database: {len(meetings)}")
    for m in meetings:
        print(f"  - {m['title']} ({m['date']})")

asyncio.run(test())