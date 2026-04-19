"""Generate player bio embeddings and create the Neo4j vector index."""
from __future__ import annotations

from pathlib import Path
import sys
import time

from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    require_neo4j,
)

VECTOR_INDEX = "player_bio_vector"


def _wait_for_index(session: object, index_name: str, timeout_seconds: int = 120) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        row = session.run(
            "SHOW INDEXES YIELD name, state WHERE name = $name RETURN state",
            name=index_name,
        ).single()
        if row and row["state"] == "ONLINE":
            return
        time.sleep(2)
    raise TimeoutError(f"Neo4j vector index {index_name!r} did not become ONLINE.")


def generate_and_store() -> None:
    require_neo4j()
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    model = SentenceTransformer(EMBEDDING_MODEL)
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            players = session.run(
                "MATCH (p:Player) RETURN p.name AS name, coalesce(p.bio, p.name) AS bio"
            ).data()

        if not players:
            raise RuntimeError("No Player nodes found. Run graph/loader.py first.")

        print(f"Embedding {len(players)} players with {EMBEDDING_MODEL}...")
        names = [row["name"] for row in players]
        bios = [row["bio"] for row in players]
        embeddings = model.encode(
            bios,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        query = """
        UNWIND $rows AS r
        MATCH (p:Player {name: r.name})
        SET p.embedding = r.embedding
        """
        with driver.session(database=NEO4J_DATABASE) as session:
            for start in range(0, len(names), 200):
                rows = [
                    {"name": names[index], "embedding": embeddings[index].tolist()}
                    for index in range(start, min(start + 200, len(names)))
                ]
                session.execute_write(lambda tx, data=rows: tx.run(query, rows=data).consume())
                print(f"Stored {min(start + 200, len(names))}/{len(names)}")

            session.run(
                f"""
                CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS
                FOR (p:Player) ON (p.embedding)
                OPTIONS {{indexConfig: {{
                    `vector.dimensions`: $dim,
                    `vector.similarity_function`: 'cosine'
                }}}}
                """,
                dim=EMBEDDING_DIM,
            ).consume()
            _wait_for_index(session, VECTOR_INDEX)

        print("Embeddings stored and vector index is ONLINE.")
    finally:
        driver.close()


if __name__ == "__main__":
    generate_and_store()
