import asyncio
from chains.preprocessor import preprocess_transcript
from chains.extractor import extract_meeting_info

async def test():
    with open("data/sample_meetings/meeting_1.txt") as f:
        raw = f.read()

    pre = await preprocess_transcript(raw)
    result = await extract_meeting_info(pre.cleaned_transcript)

    print("DECISIONS:")
    for d in result.decisions:
        print(f"  - {d.content} (owner: {d.owner})")

    print("\nACTION ITEMS:")
    for a in result.action_items:
        print(f"  - {a.task} (owner: {a.owner}, deadline: {a.deadline})")

    print("\nOPEN QUESTIONS:")
    for q in result.open_questions:
        print(f"  - {q}")

    print(f"\nTopics: {result.topics_discussed}")
    print(f"Attendees: {result.attendees}")
    print(f"\nTokens: {result.input_tokens} in / {result.output_tokens} out")

asyncio.run(test())