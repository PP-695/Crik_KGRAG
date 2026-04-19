"""Shared configuration for CricketMind.

Values are loaded from environment variables first, then Streamlit secrets when
running in Streamlit Community Cloud.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _get_secret(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st  # type: ignore

        if name in st.secrets:
            secret_value = st.secrets[name]
            return str(secret_value) if secret_value is not None else default
    except Exception:
        pass

    return default


NEO4J_URI = _get_secret("NEO4J_URI")
NEO4J_USER = _get_secret("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = _get_secret("NEO4J_PASSWORD")
NEO4J_DATABASE = _get_secret("NEO4J_DATABASE", "neo4j")

GROQ_API_KEY = _get_secret("GROQ_API_KEY")
GROQ_MODEL = _get_secret("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL = _get_secret("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

EMBEDDING_MODEL = _get_secret(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIM = int(_get_secret("EMBEDDING_DIM", "384") or "384")


@dataclass(frozen=True)
class SettingsStatus:
    neo4j_ready: bool
    groq_ready: bool
    missing: tuple[str, ...]


def settings_status() -> SettingsStatus:
    missing: list[str] = []
    for name, value in {
        "NEO4J_URI": NEO4J_URI,
        "NEO4J_USER": NEO4J_USER,
        "NEO4J_PASSWORD": NEO4J_PASSWORD,
    }.items():
        if not value:
            missing.append(name)

    return SettingsStatus(
        neo4j_ready=not missing,
        groq_ready=bool(GROQ_API_KEY),
        missing=tuple(missing),
    )


def require_neo4j() -> None:
    status = settings_status()
    if not status.neo4j_ready:
        missing = ", ".join(status.missing)
        raise RuntimeError(f"Missing Neo4j configuration: {missing}")
