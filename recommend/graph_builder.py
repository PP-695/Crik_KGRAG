"""Verify the synthetic fantasy selection graph."""
from __future__ import annotations

from pathlib import Path
import sys

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER, require_neo4j


def verify_selection_graph() -> None:
    require_neo4j()
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            stats = session.run(
                """
                MATCH (u:User)-[pick:PICKED]->(p:Player)
                RETURN count(DISTINCT u) AS users,
                       count(DISTINCT p) AS players_picked,
                       count(pick) AS total_picks,
                       round(avg(pick.points_scored), 1) AS avg_points
                """
            ).single()
        print("Selection graph stats:")
        if not stats:
            print("  No PICKED relationships found.")
            return
        for key, value in dict(stats).items():
            print(f"  {key}: {value}")
    finally:
        driver.close()


if __name__ == "__main__":
    verify_selection_graph()
