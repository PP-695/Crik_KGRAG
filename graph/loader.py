"""Load processed CricketMind CSVs into Neo4j."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER, require_neo4j

PROCESSED = ROOT / "data" / "processed"
SCHEMA = Path(__file__).with_name("schema.cypher")
BATCH_SIZE = 500


def _records(path: Path, fill: Any = "") -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run data/parse_matches.py first.")
    frame = pd.read_csv(path).fillna(fill)
    return frame.to_dict("records")


def _write_batch(session: Any, query: str, rows: list[dict[str, Any]]) -> None:
    for start in range(0, len(rows), BATCH_SIZE):
        chunk = rows[start : start + BATCH_SIZE]
        session.execute_write(lambda tx, data=chunk: tx.run(query, rows=data).consume())


def _schema_statements() -> list[str]:
    text = SCHEMA.read_text(encoding="utf-8")
    return [part.strip() for part in text.split(";") if part.strip()]


def apply_schema(session: Any) -> None:
    for statement in _schema_statements():
        session.execute_write(lambda tx, query=statement: tx.run(query).consume())


MERGE_TEAM = """
UNWIND $rows AS r
MERGE (:Team {name: r.name})
"""

MERGE_SEASON = """
UNWIND $rows AS r
MERGE (:Season {year: toString(r.year)})
"""

MERGE_VENUE = """
UNWIND $rows AS r
MERGE (v:Venue {name: r.venue})
SET v.city = r.city
"""

MERGE_MATCH = """
UNWIND $rows AS r
MATCH (s:Season {year: toString(r.season)})
MATCH (v:Venue {name: r.venue})
MATCH (t1:Team {name: r.team1})
MATCH (t2:Team {name: r.team2})
MERGE (m:Match {match_id: toString(r.match_id)})
SET m.date = toString(r.date),
    m.result = toString(r.result),
    m.margin_runs = toInteger(r.margin_runs),
    m.margin_wickets = toInteger(r.margin_wickets),
    m.toss_winner = toString(r.toss_winner),
    m.toss_decision = toString(r.toss_decision)
MERGE (m)-[:PART_OF]->(s)
MERGE (m)-[:PLAYED_AT]->(v)
MERGE (m)-[:INVOLVES]->(t1)
MERGE (m)-[:INVOLVES]->(t2)
WITH m, r, t1, t2
FOREACH (_ IN CASE WHEN r.winner IS NOT NULL AND toString(r.winner) <> '' THEN [1] ELSE [] END |
  SET m.winner = toString(r.winner)
)
WITH m, r
OPTIONAL MATCH (w:Team {name: r.winner})
FOREACH (_ IN CASE WHEN w IS NULL THEN [] ELSE [1] END |
  MERGE (w)-[:WON]->(m)
)
WITH m, r
OPTIONAL MATCH (loser:Team {name: CASE WHEN r.winner = r.team1 THEN r.team2 WHEN r.winner = r.team2 THEN r.team1 ELSE '' END})
FOREACH (_ IN CASE WHEN loser IS NULL THEN [] ELSE [1] END |
  MERGE (loser)-[:LOST]->(m)
)
"""

MERGE_PLAYER = """
UNWIND $rows AS r
MERGE (p:Player {name: r.name})
SET p.player_id = toString(r.player_id),
    p.teams = toString(r.teams),
    p.seasons = toString(r.seasons),
    p.bio = 'IPL player ' + r.name + ' who has represented ' + r.teams + ' across seasons ' + r.seasons
WITH p, r
UNWIND split(toString(r.teams), '|') AS team_name
MATCH (t:Team {name: team_name})
MERGE (p)-[:PLAYED_FOR]->(t)
"""

MERGE_BATTING = """
UNWIND $rows AS r
MATCH (p:Player {name: r.player})
MATCH (m:Match {match_id: toString(r.match_id)})
MERGE (p)-[b:BATTED_IN]->(m)
SET b.team = toString(r.team),
    b.runs = toInteger(r.runs),
    b.balls = toInteger(r.balls),
    b.fours = toInteger(r.fours),
    b.sixes = toInteger(r.sixes),
    b.strike_rate = toFloat(r.strike_rate)
"""

MERGE_BOWLING = """
UNWIND $rows AS r
MATCH (p:Player {name: r.player})
MATCH (m:Match {match_id: toString(r.match_id)})
MERGE (p)-[bw:BOWLED_IN]->(m)
SET bw.team = toString(r.team),
    bw.overs = toFloat(r.overs),
    bw.balls = toInteger(r.balls),
    bw.runs_conceded = toInteger(r.runs_conceded),
    bw.wickets = toInteger(r.wickets),
    bw.economy = toFloat(r.economy)
"""

MERGE_SELECTION = """
UNWIND $rows AS r
MERGE (u:User {user_id: r.user_id})
WITH u, r
MATCH (p:Player {name: r.player})
MERGE (u)-[pick:PICKED {match_day: toInteger(r.match_day)}]->(p)
SET pick.points_scored = toInteger(r.points_scored)
"""


def load_all() -> None:
    require_neo4j()
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        matches = _records(PROCESSED / "matches.csv")
        players = _records(PROCESSED / "players.csv")
        batting = _records(PROCESSED / "batting.csv", fill=0)
        bowling = _records(PROCESSED / "bowling.csv", fill=0)
        selections = _records(PROCESSED / "selections.csv", fill=0)

        teams = sorted(
            {row["team1"] for row in matches if row.get("team1")}
            | {row["team2"] for row in matches if row.get("team2")}
        )
        seasons = sorted({str(row["season"]) for row in matches if row.get("season")})
        venues = {
            (row["venue"], row["city"]): {"venue": row["venue"], "city": row["city"]}
            for row in matches
            if row.get("venue")
        }

        with driver.session(database=NEO4J_DATABASE) as session:
            print("Applying schema...")
            apply_schema(session)
            print("Loading teams...")
            _write_batch(session, MERGE_TEAM, [{"name": team} for team in teams])
            print("Loading seasons...")
            _write_batch(session, MERGE_SEASON, [{"year": season} for season in seasons])
            print("Loading venues...")
            _write_batch(session, MERGE_VENUE, list(venues.values()))
            print("Loading matches...")
            _write_batch(session, MERGE_MATCH, matches)
            print("Loading players...")
            _write_batch(session, MERGE_PLAYER, players)
            print("Loading batting records...")
            _write_batch(session, MERGE_BATTING, batting)
            print("Loading bowling records...")
            _write_batch(session, MERGE_BOWLING, bowling)
            print("Loading synthetic selection graph...")
            _write_batch(session, MERGE_SELECTION, selections)
        print("Graph loaded successfully.")
    finally:
        driver.close()


if __name__ == "__main__":
    load_all()
