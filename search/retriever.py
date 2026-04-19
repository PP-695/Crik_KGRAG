"""Direct Neo4j retrieval functions for CricketSearch."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from neo4j import GraphDatabase
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL,
    GROQ_API_KEY,
    GROQ_BASE_URL,
    GROQ_MODEL,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    require_neo4j,
)

VECTOR_INDEX = "player_bio_vector"


@lru_cache(maxsize=1)
def _driver() -> Any:
    require_neo4j()
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


@lru_cache(maxsize=1)
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _groq_client() -> OpenAI | None:
    if not GROQ_API_KEY:
        return None
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)


def _run(cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    with _driver().session(database=NEO4J_DATABASE) as session:
        return session.run(cypher, params or {}).data()


def vector_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Semantic search over Player.bio embeddings."""
    embedding = _embedder().encode(query, normalize_embeddings=True).tolist()
    cypher = """
    CALL db.index.vector.queryNodes($index, $k, $embedding)
    YIELD node AS p, score
    RETURN p.name AS player, p.bio AS bio, p.teams AS teams, p.seasons AS seasons, score
    ORDER BY score DESC
    """
    try:
        return _run(cypher, {"index": VECTOR_INDEX, "k": top_k, "embedding": embedding})
    except Exception as exc:
        raise RuntimeError(
            "Vector search failed. Run embeddings/generate.py and confirm "
            "the player_bio_vector index is ONLINE."
        ) from exc


def keyword_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Full-text search over player names and bios."""
    cypher = """
    CALL db.index.fulltext.queryNodes('player_bio_fulltext', $query, {limit: $k})
    YIELD node AS p, score
    RETURN p.name AS player, p.bio AS bio, p.teams AS teams, p.seasons AS seasons, score
    ORDER BY score DESC
    """
    return _run(cypher, {"query": query, "k": top_k})


def hybrid_search(
    query: str,
    team_filter: str | None = None,
    season_filter: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Vector search with optional team and season graph filters."""
    embedding = _embedder().encode(query, normalize_embeddings=True).tolist()
    where_clauses: list[str] = []
    params: dict[str, Any] = {"index": VECTOR_INDEX, "k": max(top_k * 4, top_k), "embedding": embedding, "limit": top_k}

    if team_filter:
        where_clauses.append(
            "EXISTS { (p)-[:PLAYED_FOR]->(t:Team) WHERE toLower(t.name) CONTAINS toLower($team) }"
        )
        params["team"] = team_filter
    if season_filter:
        where_clauses.append(
            "EXISTS { (p)-[:BATTED_IN|BOWLED_IN]->(:Match)-[:PART_OF]->(:Season {year: $season}) }"
        )
        params["season"] = season_filter

    where = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""
    cypher = f"""
    CALL db.index.vector.queryNodes($index, $k, $embedding)
    YIELD node AS p, score
    {where}
    RETURN p.name AS player, p.bio AS bio, p.teams AS teams, p.seasons AS seasons, score
    ORDER BY score DESC
    LIMIT $limit
    """
    try:
        return _run(cypher, params)
    except Exception as exc:
        raise RuntimeError(
            "Hybrid search failed. Run embeddings/generate.py and confirm "
            "the player_bio_vector index is ONLINE."
        ) from exc


CYPHER_QUERIES: dict[str, str] = {
    "top_run_scorers": """
        MATCH (p:Player)-[b:BATTED_IN]->(:Match)
        RETURN p.name AS player, sum(b.runs) AS total_runs, sum(b.balls) AS balls
        ORDER BY total_runs DESC
        LIMIT $limit
    """,
    "top_wicket_takers": """
        MATCH (p:Player)-[bw:BOWLED_IN]->(:Match)
        RETURN p.name AS player, sum(bw.wickets) AS wickets, sum(bw.runs_conceded) AS runs_conceded
        ORDER BY wickets DESC
        LIMIT $limit
    """,
    "top_scorers_venue": """
        MATCH (p:Player)-[b:BATTED_IN]->(m:Match)-[:PLAYED_AT]->(v:Venue)
        WHERE toLower(v.name) CONTAINS toLower($venue)
        RETURN p.name AS player, v.name AS venue, sum(b.runs) AS total_runs
        ORDER BY total_runs DESC
        LIMIT $limit
    """,
    "season_top_scorers": """
        MATCH (p:Player)-[b:BATTED_IN]->(:Match)-[:PART_OF]->(s:Season {year: $season})
        RETURN p.name AS player, s.year AS season, sum(b.runs) AS total_runs
        ORDER BY total_runs DESC
        LIMIT $limit
    """,
    "venue_win_rate": """
        MATCH (t:Team)-[:WON]->(m:Match)-[:PLAYED_AT]->(v:Venue)
        WHERE toLower(t.name) CONTAINS toLower($team)
          AND toLower(v.name) CONTAINS toLower($venue)
        WITH t, v, count(m) AS wins
        MATCH (t)-[:WON|LOST]->(m2:Match)-[:PLAYED_AT]->(v)
        WITH t, v, wins, count(m2) AS total
        RETURN t.name AS team, v.name AS venue, wins, total,
               round(wins * 100.0 / total, 1) AS win_pct
        ORDER BY win_pct DESC
        LIMIT $limit
    """,
    "multi_team_players": """
        MATCH (p:Player)-[:PLAYED_FOR]->(t1:Team),
              (p)-[:PLAYED_FOR]->(t2:Team)
        WHERE t1.name <> t2.name
          AND toLower(t1.name) CONTAINS toLower($team1)
          AND toLower(t2.name) CONTAINS toLower($team2)
        RETURN DISTINCT p.name AS player, t1.name AS team1, t2.name AS team2
        ORDER BY player
        LIMIT $limit
    """,
    "player_team_history": """
        MATCH (p:Player)-[:PLAYED_FOR]->(t:Team)
        WHERE toLower(p.name) CONTAINS toLower($player)
        RETURN p.name AS player, collect(DISTINCT t.name) AS teams
        ORDER BY player
        LIMIT $limit
    """,
}


def cypher_search(query_name: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run one of the explicit read-only graph queries."""
    cypher = CYPHER_QUERIES.get(query_name)
    if not cypher:
        raise ValueError(f"Unknown safe graph query: {query_name}")
    merged = {"limit": 10}
    merged.update(params or {})
    return _run(cypher, merged)


def format_context(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No matching graph rows were found."
    lines = []
    for row in rows:
        parts = [f"{key}: {value}" for key, value in row.items()]
        lines.append("; ".join(parts))
    return "\n".join(lines)


def ask_llm(question: str, context: str) -> str:
    """Generate a grounded answer from retrieved context."""
    client = _groq_client()
    if not client:
        return (
            "Groq is not configured, so I cannot generate a narrative answer yet.\n\n"
            f"Retrieved context:\n{context}"
        )

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are CricketMind, an expert IPL analyst. Answer only "
                    "from the provided context. If the context is insufficient, "
                    "say what is missing."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        max_tokens=512,
        temperature=0.1,
    )
    return response.choices[0].message.content or ""
