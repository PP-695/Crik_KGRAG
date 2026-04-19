"""Compute player similarity using local KNN-style cosine similarity."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
from neo4j import GraphDatabase
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER, require_neo4j

PROCESSED = Path(__file__).parent.parent / "data" / "processed"


def _load_features(min_innings: int) -> pd.DataFrame:
    batting = pd.read_csv(PROCESSED / "batting.csv")
    bowling = pd.read_csv(PROCESSED / "bowling.csv")

    bat_stats = (
        batting.groupby("player")
        .agg(
            innings=("runs", "count"),
            avg_runs=("runs", "mean"),
            avg_sr=("strike_rate", "mean"),
            avg_fours=("fours", "mean"),
            avg_sixes=("sixes", "mean"),
        )
        .reset_index()
    )
    bat_stats = bat_stats[bat_stats["innings"] >= min_innings]

    bowl_stats = (
        bowling.groupby("player")
        .agg(
            bowling_matches=("wickets", "count"),
            avg_wickets=("wickets", "mean"),
            avg_economy=("economy", "mean"),
        )
        .reset_index()
    )

    return bat_stats.merge(bowl_stats, on="player", how="left").fillna(0)


def compute_knn(top_k: int = 5, min_innings: int = 10) -> None:
    require_neo4j()
    features = _load_features(min_innings)
    if features.empty:
        raise RuntimeError("No players met the min_innings threshold.")

    columns = ["avg_runs", "avg_sr", "avg_fours", "avg_sixes", "avg_wickets", "avg_economy"]
    matrix = MinMaxScaler().fit_transform(features[columns].values)
    similarity = cosine_similarity(matrix)
    players = features["player"].tolist()

    pairs: list[dict[str, Any]] = []
    for row_index, player in enumerate(players):
        scores = list(enumerate(similarity[row_index]))
        scores.sort(key=lambda item: item[1], reverse=True)
        for other_index, score in scores[1 : top_k + 1]:
            pairs.append(
                {
                    "p1": player,
                    "p2": players[other_index],
                    "score": round(float(score), 4),
                }
            )

    query = """
    UNWIND $rows AS r
    MATCH (p1:Player {name: r.p1})
    MATCH (p2:Player {name: r.p2})
    MERGE (p1)-[s:SIMILAR_TO]->(p2)
    SET s.similarity = toFloat(r.score)
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            for start in range(0, len(pairs), 500):
                rows = pairs[start : start + 500]
                session.execute_write(lambda tx, data=rows: tx.run(query, rows=data).consume())
        print(f"KNN wrote {len(pairs)} SIMILAR_TO relationships for {len(players)} players.")
    finally:
        driver.close()


if __name__ == "__main__":
    compute_knn()
