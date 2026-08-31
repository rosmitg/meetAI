import os
import json
import anthropic
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

class RiskFlag(BaseModel):
    description: str
    severity: str  # low, medium, high

class AnalysisResult(BaseModel):
    contradictions: list[str]
    recurring_themes: list[str]
    risk_flags: list[RiskFlag]
    input_tokens: int
    output_tokens: int


ANALYST_PROMPT = """You are analyzing a meeting's decisions against related decisions from past meetings.

Current meeting decisions:
{current_decisions}

Related past decisions found via search:
{past_decisions}

Your job:
1. contradictions: does any current decision conflict with or reverse a past decision? Be specific, cite both.
2. recurring_themes: is the same topic/problem being raised repeatedly across meetings without resolution? Only flag if genuinely repeated (2+ times).
3. risk_flags: concerning patterns like one person owning too many items, unresolved complaints, delayed decisions. Rate severity low/medium/high.

Only flag things with real evidence from the provided data. Do not speculate beyond what's given.

Return ONLY valid JSON:
{{
  "contradictions": [""],
  "recurring_themes": [""],
  "risk_flags": [{{"description": "", "severity": ""}}]
}}"""


async def analyze_meeting(current_decisions: list[str], past_context: dict) -> AnalysisResult:
    # Pair each current decision explicitly with its own retrieved matches
    paired_blocks = []
    for decision in current_decisions:
        matches = past_context.get(decision, [])
        if matches:
            match_lines = "\n".join(
                f"    - {m['content']} ({m['title']}, {m['date']}, similarity {m['similarity']:.2f})"
                for m in matches
            )
            paired_blocks.append(
                f"CURRENT DECISION: {decision}\n  RELATED PAST DECISIONS:\n{match_lines}"
            )
        else:
            paired_blocks.append(
                f"CURRENT DECISION: {decision}\n  RELATED PAST DECISIONS: none found"
            )

    paired_formatted = "\n\n".join(paired_blocks)

    prompt = ANALYST_PROMPT.format(
        current_decisions=paired_formatted,
        past_decisions="(included above, paired per decision)"
    )

    response = await client.messages.create(
        model=os.getenv("CLASSIFIER_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.content[0].text.strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        parsed = json.loads(match.group()) if match else {
            "contradictions": [], "recurring_themes": [], "risk_flags": []
        }

    return AnalysisResult(
        **parsed,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens
    )