"""LangChain-backed recommendation helpers for CricketAdvisor."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_neo4j import Neo4jGraph

from config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    require_neo4j,
)

FORBIDDEN_CYPHER = re.compile(
    r"\b(CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP|LOAD\s+CSV|CREATE\s+INDEX|"
    r"CREATE\s+CONSTRAINT|DROP\s+INDEX|DROP\s+CONSTRAINT|CALL\s+dbms|CALL\s+apoc)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _graph() -> Neo4jGraph:
    require_neo4j()
    return Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE,
    )


@lru_cache(maxsize=1)
def _llm() -> ChatGroq | None:
    if not GROQ_API_KEY:
        return None
    return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=0.0)


def assert_read_only_cypher(cypher: str) -> None:
    stripped = cypher.strip()
    if ";" in stripped.rstrip(";"):
        raise ValueError("Multiple Cypher statements are not allowed.")
    if FORBIDDEN_CYPHER.search(stripped):
        raise ValueError("Only read-only Cypher queries are allowed.")
    if not stripped.upper().startswith(("MATCH", "WITH", "UNWIND", "RETURN")):
        raise ValueError("Graph Q&A only permits read-only MATCH/WITH/UNWIND/RETURN queries.")


def _query(cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    assert_read_only_cypher(cypher)
    return _graph().query(cypher, params or {})


def recommend_similar_players(player_name: str, top_k: int = 5) -> list[dict[str, Any]]:
    return _query(
        """
        MATCH (p:Player)
        WHERE toLower(p.name) CONTAINS toLower($name)
        MATCH (p)-[s:SIMILAR_TO]->(similar:Player)
        RETURN similar.name AS player,
               coalesce(similar.community_label, 'Unknown') AS role,
               round(s.similarity * 100, 1) AS similarity_pct
        ORDER BY s.similarity DESC
        LIMIT $limit
        """,
        {"name": player_name, "limit": top_k},
    )


def collaborative_recommendations(player_name: str, top_k: int = 5) -> list[dict[str, Any]]:
    return _query(
        """
        MATCH (:User)-[:PICKED]->(seed:Player)
        WHERE toLower(seed.name) CONTAINS toLower($name)
        WITH collect(DISTINCT seed) AS seeds
        UNWIND seeds AS seed
        MATCH (fan:User)-[:PICKED]->(seed)
        MATCH (fan)-[pick:PICKED]->(other:Player)
        WHERE NOT other IN seeds
        WITH other.name AS player,
             coalesce(other.community_label, 'Unknown') AS role,
             avg(pick.points_scored) AS avg_points,
             count(pick) AS times_picked
        WHERE times_picked >= 2
        RETURN player, role, round(avg_points, 1) AS avg_points, times_picked
        ORDER BY avg_points DESC
        LIMIT $limit
        """,
        {"name": player_name, "limit": top_k},
    )


def _top_players_by_role() -> list[dict[str, Any]]:
    return _query(
        """
        MATCH (u:User)-[pick:PICKED]->(p:Player)
        WHERE p.community_label IS NOT NULL
        WITH p.name AS player,
             p.community_label AS role,
             avg(pick.points_scored) AS avg_points,
             count(pick) AS picks
        WHERE picks >= 2
        ORDER BY role, avg_points DESC
        WITH role, collect({player: player, avg_points: round(avg_points, 1)})[0..4] AS top_players
        RETURN role, top_players
        ORDER BY role
        """
    )


def build_balanced_team(match_conditions: str) -> dict[str, Any]:
    community_data = _top_players_by_role()
    if not community_data:
        return {
            "community_data": [],
            "team_recommendation": "No community data found. Run recommend/community.py first.",
        }

    llm = _llm()
    if not llm:
        selected = []
        for group in community_data:
            selected.extend(group["top_players"][:2])
        names = [row["player"] for row in selected[:11]]
        return {
            "community_data": community_data,
            "team_recommendation": "Groq is not configured. Deterministic top-11 suggestion:\n"
            + "\n".join(f"{index}. {name}" for index, name in enumerate(names, start=1)),
        }

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a fantasy cricket selector. Pick exactly 11 players from the supplied data.",
            ),
            (
                "human",
                "Match conditions: {conditions}\n\nAvailable players by role:\n{data}\n\n"
                "Return an 11-player team with short reasoning.",
            ),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return {
        "community_data": community_data,
        "team_recommendation": chain.invoke(
            {"conditions": match_conditions, "data": str(community_data)}
        ),
    }


def ask_graph(question: str) -> str:
    """Answer common graph questions using predefined read-only Cypher patterns."""
    lowered = question.lower()
    season_match = re.search(r"(20\d{2})", question)
    season = season_match.group(1) if season_match else None

    if "wicket" in lowered and season:
        rows = _query(
            """
            MATCH (p:Player)-[bw:BOWLED_IN]->(:Match)-[:PART_OF]->(s:Season {year: $season})
            RETURN p.name AS player, sum(bw.wickets) AS wickets
            ORDER BY wickets DESC
            LIMIT 10
            """,
            {"season": season},
        )
        return _summarize_rows(f"Top wicket takers in {season}", rows)

    if ("run" in lowered or "scorer" in lowered) and season:
        rows = _query(
            """
            MATCH (p:Player)-[b:BATTED_IN]->(:Match)-[:PART_OF]->(s:Season {year: $season})
            RETURN p.name AS player, sum(b.runs) AS runs
            ORDER BY runs DESC
            LIMIT 10
            """,
            {"season": season},
        )
        return _summarize_rows(f"Top run scorers in {season}", rows)

    teams_match = re.search(r"teams? did (.+?) play", lowered)
    if teams_match:
        player = teams_match.group(1).strip()
        rows = _query(
            """
            MATCH (p:Player)-[:PLAYED_FOR]->(t:Team)
            WHERE toLower(p.name) CONTAINS toLower($player)
            RETURN p.name AS player, collect(DISTINCT t.name) AS teams
            ORDER BY player
            LIMIT 5
            """,
            {"player": player},
        )
        return _summarize_rows("Player team history", rows)

    return (
        "I can answer guarded graph questions such as 'Who took the most wickets "
        "in IPL 2023?', 'Who scored the most runs in 2023?', or "
        "'Which teams did MS Dhoni play for?'."
    )


def _summarize_rows(title: str, rows: list[dict[str, Any]]) -> str:
    if not rows:
        return f"{title}: no matching rows found."
    lines = [title]
    for index, row in enumerate(rows, start=1):
        detail = ", ".join(f"{key}: {value}" for key, value in row.items())
        lines.append(f"{index}. {detail}")
    return "\n".join(lines)
