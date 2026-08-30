from database.connection import get_pool
from database.embeddings import embed_text

RELEVANCE_THRESHOLD = 0.35  # cosine similarity floor to count as "relevant"
MIN_RESULTS_WANTED = 1

async def _search_decisions(query: str, limit: int = 5, exclude_meeting_id=None):
    pool = await get_pool()
    query_embedding = embed_text(query)

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT d.content, d.owner, d.context, m.title, m.date,
                   1 - (d.embedding <=> $1::vector) AS similarity
            FROM decisions d
            JOIN meetings m ON m.id = d.meeting_id
            WHERE ($2::uuid IS NULL OR d.meeting_id != $2)
            ORDER BY d.embedding <=> $1::vector
            LIMIT $3
            """,
            str(query_embedding), exclude_meeting_id, limit
        )
    return [dict(r) for r in rows]


async def retrieve_related_context(topics: list[str], exclude_meeting_id=None) -> dict:
    """
    Agentic step: for each topic, search past decisions.
    If a topic returns nothing relevant, try a broader
    reformulated query before giving up on it.
    This is the decision-making loop that makes this an agent.
    """
    all_results = {}

    for topic in topics:
        results = await _search_decisions(topic, exclude_meeting_id=exclude_meeting_id)
        relevant = [r for r in results if r["similarity"] >= RELEVANCE_THRESHOLD]

        if len(relevant) < MIN_RESULTS_WANTED and results:
            # decision point: initial query too narrow, broaden and retry once
            broader_query = topic.split()[0] if len(topic.split()) > 1 else topic
            retry_results = await _search_decisions(broader_query, exclude_meeting_id=exclude_meeting_id)
            relevant = [r for r in retry_results if r["similarity"] >= RELEVANCE_THRESHOLD]

        if relevant:
            all_results[topic] = relevant

    return all_results