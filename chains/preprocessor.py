import os
import re
import anthropic
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

FILLER_PATTERNS = [
    r'\bum\b', r'\buh\b', r'\byou know\b',
]

class PreprocessResult(BaseModel):
    cleaned_transcript: str
    original_length: int
    cleaned_length: int
    compression_ratio: float
    content_check_passed: bool
    missing_entities: list[str]
    fallback_used: bool
    input_tokens: int
    output_tokens: int


def rule_based_clean(text: str) -> str:
    cleaned = text
    for pattern in FILLER_PATTERNS:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r' {2,}', ' ', cleaned)
    return cleaned


def extract_entities(text: str) -> set:
    numbers = re.findall(r'\b\d+\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b', text.lower())
    proper_nouns = re.findall(r'\b[A-Z][a-z]+\b', text)
    stopwords = {"The", "This", "That", "Okay", "So", "Also", "Yeah"}
    proper_nouns = [p for p in proper_nouns if p not in stopwords]
    return set(numbers) | set(proper_nouns)


def check_content_preserved(raw: str, cleaned: str) -> tuple[bool, list]:
    raw_entities = extract_entities(raw)
    cleaned_entities = extract_entities(cleaned)
    missing = list(raw_entities - cleaned_entities)
    return len(missing) == 0, missing


async def preprocess_transcript(raw_transcript: str) -> PreprocessResult:
    rule_cleaned = rule_based_clean(raw_transcript)

    prompt = f"""You are cleaning a raw voice-to-text meeting transcript for downstream analysis.

Your job:
1. Resolve self-corrections to their FINAL stated value
2. Remove filler words, false starts, and stutters
3. Preserve ALL actual content, decisions, names, numbers, and context exactly
4. Preserve speaker labels and turn structure
5. Keep jokes/tangents but do not let them bleed into factual statements
6. Do NOT summarize. Only clean noise.

Raw transcript:
{rule_cleaned}

Return ONLY the cleaned transcript, same format (Speaker: text), nothing else."""

    input_tokens = output_tokens = 0
    fallback_used = False

    try:
        response = await client.messages.create(
            model=os.getenv("CLASSIFIER_MODEL", "claude-haiku-4-5-20251001"),
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}]
        )
        cleaned = response.content[0].text.strip()
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
    except Exception as e:
        print(f"⚠️  LLM cleaning failed ({e}), falling back to rule-based only")
        cleaned = rule_cleaned
        fallback_used = True

    ratio = len(cleaned) / len(raw_transcript) if raw_transcript else 0

    if not fallback_used and (ratio < 0.6 or ratio > 1.05):
        cleaned = rule_cleaned
        fallback_used = True
        ratio = len(cleaned) / len(raw_transcript) if raw_transcript else 0

    passed, missing = check_content_preserved(raw_transcript, cleaned)

    return PreprocessResult(
        cleaned_transcript=cleaned,
        original_length=len(raw_transcript),
        cleaned_length=len(cleaned),
        compression_ratio=round(ratio, 3),
        content_check_passed=passed,
        missing_entities=missing,
        fallback_used=fallback_used,
        input_tokens=input_tokens,
        output_tokens=output_tokens
    )