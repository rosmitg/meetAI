import asyncio
from chains.preprocessor import preprocess_transcript

async def test():
    with open("data/sample_meetings/meeting_1.txt") as f:
        raw = f.read()

    result = await preprocess_transcript(raw)

    print("CLEANED TRANSCRIPT:\n")
    print(result.cleaned_transcript)
    print("\n" + "=" * 50)
    print(f"Original:          {result.original_length} chars")
    print(f"Cleaned:           {result.cleaned_length} chars")
    print(f"Compression ratio: {result.compression_ratio}")
    print(f"Fallback used:     {result.fallback_used}")
    print(f"Content check:     {'PASSED' if result.content_check_passed else 'FAILED'}")
    if result.missing_entities:
        print(f"Missing entities:  {result.missing_entities}")
    print(f"Tokens: {result.input_tokens} in / {result.output_tokens} out")

asyncio.run(test())