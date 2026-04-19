"""Optional Haystack 2 pipeline for CricketSearch.

The Streamlit app uses `search.retriever` as the reliable path. This module is
kept isolated because the external `neo4j-haystack` API can change between
releases.
"""
from __future__ import annotations

from haystack import Pipeline
from haystack.components.builders import PromptBuilder
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack.components.generators import OpenAIGenerator
from haystack.utils import Secret
from neo4j_haystack import Neo4jDocumentStore, Neo4jEmbeddingRetriever

from config import (
    EMBEDDING_DIM,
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

PROMPT_TEMPLATE = """
You are CricketMind, an IPL knowledge assistant.
Answer using only the context below.

Context:
{% for doc in documents %}
- {{ doc.content }}
{% endfor %}

Question: {{ question }}
Answer:
"""


def build_search_pipeline() -> Pipeline:
    """Build a Haystack pipeline over the Neo4j Player vector index."""
    require_neo4j()
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required for the Haystack generator.")

    document_store = Neo4jDocumentStore(
        url=NEO4J_URI,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE,
        embedding_dim=EMBEDDING_DIM,
        embedding_field="embedding",
        index="player_bio_vector",
        node_label="Player",
    )

    pipe = Pipeline()
    pipe.add_component("embedder", SentenceTransformersTextEmbedder(model=EMBEDDING_MODEL))
    pipe.add_component("retriever", Neo4jEmbeddingRetriever(document_store=document_store, top_k=5))
    pipe.add_component("prompt", PromptBuilder(template=PROMPT_TEMPLATE))
    pipe.add_component(
        "llm",
        OpenAIGenerator(
            api_key=Secret.from_token(GROQ_API_KEY),
            api_base_url=GROQ_BASE_URL,
            model=GROQ_MODEL,
            generation_kwargs={"max_tokens": 512, "temperature": 0.1},
        ),
    )
    pipe.connect("embedder.embedding", "retriever.query_embedding")
    pipe.connect("retriever.documents", "prompt.documents")
    pipe.connect("prompt.prompt", "llm.prompt")
    return pipe


def run_search_pipeline(pipe: Pipeline, question: str) -> str:
    result = pipe.run({"embedder": {"text": question}, "prompt": {"question": question}})
    return result["llm"]["replies"][0]
