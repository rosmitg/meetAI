import json
from database.connection import get_pool
from database.embeddings import embed_text

async def save_meeting(title, date, transcript, brief, extraction_result):
    pool = await get_pool()
    embedding = embed_text(brief)

    async with pool.acquire() as conn:
        meeting_id = await conn.fetchval(
            """
            INSERT INTO meetings (title, date, transcript, brief, embedding)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING id
            """,
            title, date, transcript, brief, str(embedding)
        )

        for d in extraction_result.decisions:
            dec_embedding = embed_text(d.content)
            await conn.execute(
                """
                INSERT INTO decisions (meeting_id, content, owner, context, embedding)
                VALUES ($1, $2, $3, $4, $5)
                """,
                meeting_id, d.content, d.owner, d.context, str(dec_embedding)
            )

        for a in extraction_result.action_items:
            await conn.execute(
                """
                INSERT INTO action_items (meeting_id, task, owner, deadline)
                VALUES ($1, $2, $3, $4)
                """,
                meeting_id, a.task, a.owner, a.deadline
            )

    return meeting_id


async def get_all_meetings():
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, title, date, brief FROM meetings ORDER BY date ASC"
        )
    return [dict(r) for r in rows]