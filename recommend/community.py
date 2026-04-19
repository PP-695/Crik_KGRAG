"""Detect player communities with NetworkX + Louvain."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import networkx as nx
import pandas as pd
from neo4j import GraphDatabase

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import community as community_louvain

from config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER, require_neo4j

PROCESSED = ROOT / "data" / "processed"

COMMUNITY_LABELS = {
    0: "Power Hitter",
    1: "Anchor Batter",
    2: "Pace Bowler",
    3: "Spin Bowler",
    4: "All-Rounder",
    5: "Finisher",
    6: "Opener",
    7: "Death Bowler",
}


def _co_appearance_graph() -> nx.Graph:
    batting = pd.read_csv(PROCESSED / "batting.csv")
    bowling = pd.read_csv(PROCESSED / "bowling.csv")
    appearances = pd.concat(
        [
            batting[["match_id", "player", "team"]],
            bowling[["match_id", "player", "team"]],
        ],
        ignore_index=True,
    ).drop_duplicates()

    graph = nx.Graph()
    for (_match_id, _team), group in appearances.groupby(["match_id", "team"]):
        players = group["player"].tolist()
        for left in range(len(players)):
            for right in range(left + 1, len(players)):
                if graph.has_edge(players[left], players[right]):
                    graph[players[left]][players[right]]["weight"] += 1
                else:
                    graph.add_edge(players[left], players[right], weight=1)
    return graph


def detect_communities() -> None:
    require_neo4j()
    graph = _co_appearance_graph()
    if graph.number_of_nodes() == 0:
        raise RuntimeError("No player co-appearance graph could be built.")

    partition = community_louvain.best_partition(graph, weight="weight", random_state=42)
    rows: list[dict[str, Any]] = []
    for player, community_id in partition.items():
        rows.append(
            {
                "player": player,
                "community_id": int(community_id),
                "community_label": COMMUNITY_LABELS.get(
                    community_id % len(COMMUNITY_LABELS), f"Group {community_id}"
                ),
            }
        )

    query = """
    UNWIND $rows AS r
    MATCH (p:Player {name: r.player})
    SET p.community_id = toInteger(r.community_id),
        p.community_label = r.community_label
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            for start in range(0, len(rows), 500):
                chunk = rows[start : start + 500]
                session.execute_write(lambda tx, data=chunk: tx.run(query, rows=data).consume())
        print(f"Louvain wrote {len(rows)} player community labels.")
    finally:
        driver.close()


if __name__ == "__main__":
    detect_communities()
