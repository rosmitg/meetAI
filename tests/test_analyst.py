import asyncio
from datetime import date
from chains.preprocessor import preprocess_transcript
from chains.extractor import extract_meeting_info
from chains.analyst import analyze_meeting
from agents.memory import retrieve_related_context
from database.meetings import save_meeting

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

async def main():
    # Save weeks 1-3 first, no analysis needed
    for path, title, d in MEETINGS[:3]:
        mid, _ = await process_and_save(path, title, d)
        print(f"Saved: {title} -> {mid}")

    # Now process week 4 and analyze it against weeks 1-3
    path, title, d = MEETINGS[3]
    meeting_id, extraction = await process_and_save(path, title, d)
    print(f"Saved: {title} -> {meeting_id}")

    decisions_text = [dec.content for dec in extraction.decisions]

    print("\nDEBUG - week 4 decisions:")
    for dec in decisions_text:
        print(f"  - {dec}")

    past_context = await retrieve_related_context(
        decisions_text, exclude_meeting_id=meeting_id
    )

    print("\nDEBUG - past_context (excluding self):")
    for topic, matches in past_context.items():
        print(f"  Query: {topic}")
        for m in matches:
            print(f"    [{m['similarity']:.2f}] {m['content']} ({m['title']})")

    analysis = await analyze_meeting(decisions_text, past_context)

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