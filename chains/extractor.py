import os
import json
import anthropic
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

class Decision(BaseModel):
    content: str
    owner: str | None = None
    context: str | None = None

class ActionItem(BaseModel):
    task: str
    owner: str | None = None
    deadline: str | None = None

class SentimentSignal(BaseModel):
    speaker: str
    signal: str      # e.g. "frustration", "burnout risk", "excitement"
    quote: str        # the actual thing they said
    intensity: str 

class ExtractionResult(BaseModel):
    decisions: list[Decision]
    action_items: list[ActionItem]
    open_questions: list[str]
    topics_discussed: list[str]
    attendees: list[str]
    sentiment_signals: list[SentimentSignal]
    input_tokens: int
    output_tokens: int


EXTRACTION_PROMPT = """You are extracting structured information from a cleaned meeting transcript.

Extract:
1. decisions: things the team explicitly decided or agreed on
2. action_items: concrete tasks with an owner (if stated)
3. open_questions: things raised but NOT resolved in this meeting
4. topics_discussed: short list of subject areas covered
5. attendees: names of people who spoke
6. sentiment_signals: moments where someone expresses frustration, stress,
   burnout, excitement, or strong emotion about their work situation
   (not about the product, about THEIR experience). Quote them directly.
   Intensity: low (mild comment), medium (clearly stated concern),
   high (explicit distress like "burnt out", "can't keep doing this")

Rules:
- Only extract what was actually said, do not infer beyond the text
- If an owner or deadline wasn't stated, leave it null
- A joke or tangent is NOT a decision or action item
- Distinguish decisions (concluded) from open_questions (unresolved)
- Sentiment signals must be direct quotes, not paraphrased

Transcript:
{transcript}

Return ONLY valid JSON matching this exact schema, nothing else:
{{
  "decisions": [{{"content": "", "owner": null, "context": ""}}],
  "action_items": [{{"task": "", "owner": null, "deadline": null}}],
  "open_questions": [""],
  "topics_discussed": [""],
  "attendees": [""],
  "sentiment_signals": [{{"speaker": "", "signal": "", "quote": "", "intensity": ""}}]
}}"""


async def extract_meeting_info(cleaned_transcript: str) -> ExtractionResult:
    prompt = EXTRACTION_PROMPT.format(transcript=cleaned_transcript)

    response = await client.messages.create(
        model=os.getenv("CLASSIFIER_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.content[0].text.strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        parsed = json.loads(match.group()) if match else {
        "decisions": [], "action_items": [],
        "open_questions": [], "topics_discussed": [], "attendees": [],
        "sentiment_signals": []
        }
    return ExtractionResult(
        **parsed,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens
    )