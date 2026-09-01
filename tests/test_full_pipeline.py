import asyncio
from datetime import date
from chains.preprocessor import preprocess_transcript
from chains.extractor import extract_meeting_info
from database.meetings import save_meeting, get_all_meetings
from agents.memory import retrieve_related_context

MEETINGS = [
    ("data/sample_meetings/meeting_2.txt", "Week 2", date(2026, 5, 12)),
    ("data/sample_meetings/meeting_3.txt", "Week 3", date(2026, 5, 19)),
    ("data/sample_meetings/meeting_4.txt", "Week 4", date(2026, 5, 26)),
]

async def process_meeting(path, title, meeting_date):
    with open(path) as f:
        raw = f.read()

    pre = await preprocess_transcript(raw)
    extraction = await extract_meeting_info(pre.cleaned_transcript)
    brief = "\n".join([d.content for d in extraction.decisions])

    meeting_id = await save_meeting(
        title=f"Fernback AI Weekly Sync - {title}",
        date=meeting_date,
        transcript=raw,
        brief=brief,
        extraction_result=extraction
    )
    print(f"Saved: {title} -> {meeting_id}")
    return meeting_id

async def main():
    for path, title, meeting_date in MEETINGS:
        await process_meeting(path, title, meeting_date)

    all_meetings = await get_all_meetings()
    print(f"\nTotal meetings in database: {len(all_meetings)}")
    for m in all_meetings:
        print(f"  - {m['title']} ({m['date']})")

    print("\n" + "=" * 50)
    print("TESTING MEMORY RETRIEVAL")
    print("=" * 50)

    queries = ["Redis caching", "hiring engineer", "third party vendor tool"]
    results = await retrieve_related_context(queries)

    for topic, matches in results.items():
        print(f"\nQuery: '{topic}'")
        for m in matches:
            print(f"  [{m['similarity']:.2f}] {m['content']} — {m['title']} ({m['date']})")

asyncio.run(main())