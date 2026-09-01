import asyncio
from datetime import date
from agents.supervisor import Supervisor
from database.connection import get_pool

async def reset_db():
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute('TRUNCATE decisions, action_items, sentiment_signals, meetings CASCADE')

MEETINGS = [
    ("data/sample_meetings/meeting_1.txt", "Week 1", date(2026, 5, 5)),
    ("data/sample_meetings/meeting_2.txt", "Week 2", date(2026, 5, 12)),
    ("data/sample_meetings/meeting_3.txt", "Week 3", date(2026, 5, 19)),
    ("data/sample_meetings/meeting_4.txt", "Week 4", date(2026, 5, 26)),
]

async def main():
    await reset_db()

    for path, title, d in MEETINGS:
        with open(path) as f:
            raw = f.read()

        supervisor = Supervisor()
        result = await supervisor.process_meeting(raw, title, d)

        print(f"\n{'=' * 50}")
        print(f"{title} ({d})")
        print(f"{'=' * 50}")
        print(f"Steps completed: {result.steps_completed}")
        print(f"Errors: {result.errors or 'none'}")
        print(f"Decisions: {result.decisions_count} | Action items: {result.action_items_count}")
        print(f"Contradictions: {result.contradictions_count} | Risk flags: {result.risk_flags_count}")
        print(f"Cost: ${result.total_cost_estimate} | Latency: {result.total_latency_seconds}s")
        print(f"Stage latencies: {result.stage_latencies}")
        print(f"Stage costs: {result.stage_costs}")

    print(f"\n{'=' * 50}")
    print("FINAL BRIEF (Week 4):")
    print(f"{'=' * 50}")
    print(result.brief)

asyncio.run(main())