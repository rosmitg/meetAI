import os
import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

WRITER_PROMPT = """You are writing a meeting brief for a busy founder/executive who did not attend this meeting.

Meeting: {title}
Date: {date}

Decisions made:
{decisions}

Action items:
{action_items}

Open questions:
{open_questions}

Contradictions with past decisions:
{contradictions}

Recurring themes across recent meetings:
{recurring_themes}

Risk flags:
{risk_flags}

Write a clean, scannable brief. Structure:
1. A 2-3 line summary at the top
2. Decisions (bulleted, with owner if known)
3. Action items (bulleted, owner + deadline)
4. Open questions (only if any exist)
5. Risk flags (only if any exist — lead with severity)
6. Recurring themes / connected past meetings (only if any exist)

Rules:
- Be direct, no filler, no corporate speak
- If a risk flag is HIGH severity, make sure it's impossible to miss
- Do not soften or bury bad news
- Keep it under 300 words

Output as clean markdown."""


async def write_brief(
    title: str,
    date: str,
    decisions: list,
    action_items: list,
    open_questions: list,
    contradictions: list,
    recurring_themes: list,
    risk_flags: list
) -> dict:

    decisions_text = "\n".join(f"- {d.content}" + (f" (owner: {d.owner})" if d.owner else "") for d in decisions) or "None"
    action_items_text = "\n".join(
        f"- {a.task} (owner: {a.owner or 'unassigned'}, deadline: {a.deadline or 'none stated'})"
        for a in action_items
    ) or "None"
    questions_text = "\n".join(f"- {q}" for q in open_questions) or "None"
    contradictions_text = "\n".join(f"- {c}" for c in contradictions) or "None"
    themes_text = "\n".join(f"- {t}" for t in recurring_themes) or "None"
    risks_text = "\n".join(f"- [{r.severity.upper()}] {r.description}" for r in risk_flags) or "None"

    prompt = WRITER_PROMPT.format(
        title=title, date=date,
        decisions=decisions_text,
        action_items=action_items_text,
        open_questions=questions_text,
        contradictions=contradictions_text,
        recurring_themes=themes_text,
        risk_flags=risks_text
    )

    response = await client.messages.create(
        model=os.getenv("CLASSIFIER_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "brief": response.content[0].text.strip(),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens
    }