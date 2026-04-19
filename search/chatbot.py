"""Streamlit UI for CricketSearch."""
from __future__ import annotations

import streamlit as st

from config import settings_status
from search.retriever import (
    CYPHER_QUERIES,
    ask_llm,
    cypher_search,
    format_context,
    hybrid_search,
    keyword_search,
    vector_search,
)

GRAPH_QUERY_LABELS = {
    "top_run_scorers": "Top run scorers",
    "top_wicket_takers": "Top wicket takers",
    "top_scorers_venue": "Top scorers at venue",
    "season_top_scorers": "Top scorers by season",
    "venue_win_rate": "Team win rate at venue",
    "multi_team_players": "Players shared by two teams",
    "player_team_history": "Player team history",
}


def _show_setup_warnings() -> bool:
    status = settings_status()
    if not status.neo4j_ready:
        st.warning(
            "Neo4j is not configured. Add NEO4J_URI, NEO4J_USER, and "
            "NEO4J_PASSWORD to .env or Streamlit secrets."
        )
        return False
    if not status.groq_ready:
        st.info("GROQ_API_KEY is not configured. Search results still work; LLM answers are disabled.")
    return True


def _graph_params(query_name: str) -> dict[str, object]:
    params: dict[str, object] = {"limit": st.slider("Rows", 3, 25, 10)}
    if query_name in {"top_scorers_venue", "venue_win_rate"}:
        params["venue"] = st.text_input("Venue contains", "Wankhede")
    if query_name == "venue_win_rate":
        params["team"] = st.text_input("Team contains", "Mumbai")
    if query_name == "season_top_scorers":
        params["season"] = st.text_input("Season", "2023")
    if query_name == "multi_team_players":
        params["team1"] = st.text_input("Team 1 contains", "Chennai")
        params["team2"] = st.text_input("Team 2 contains", "Mumbai")
    if query_name == "player_team_history":
        params["player"] = st.text_input("Player contains", "Dhoni")
    return params


def _render_graph_mode() -> None:
    st.subheader("Safe Graph Queries")
    query_name = st.selectbox(
        "Query",
        list(CYPHER_QUERIES.keys()),
        format_func=lambda key: GRAPH_QUERY_LABELS.get(key, key),
    )
    params = _graph_params(query_name)
    if st.button("Run graph query", type="primary"):
        try:
            rows = cypher_search(query_name, params)
            st.dataframe(rows, use_container_width=True)
            with st.expander("Cypher used"):
                st.code(CYPHER_QUERIES[query_name], language="cypher")
        except Exception as exc:
            st.error(str(exc))


def _answer_from_rows(question: str, rows: list[dict[str, object]]) -> str:
    context = format_context(rows)
    return ask_llm(question, context)


def render_chatbot() -> None:
    st.header("CricketSearch")
    st.caption("Vector search, keyword search, hybrid filters, and safe graph queries.")

    if not _show_setup_warnings():
        return

    with st.sidebar:
        st.subheader("Search Settings")
        mode = st.selectbox("Mode", ["Hybrid", "Vector only", "Keyword only", "Graph Cypher"])
        team_filter = st.text_input("Team filter", placeholder="Chennai")
        season_filter = st.text_input("Season filter", placeholder="2023")
        top_k = st.slider("Top K", 3, 15, 5)

    if mode == "Graph Cypher":
        _render_graph_mode()
        return

    if "search_messages" not in st.session_state:
        st.session_state.search_messages = []

    for message in st.session_state.search_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about IPL players, teams, seasons, or venues")
    if not prompt:
        return

    st.session_state.search_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the graph..."):
                if mode == "Vector only":
                    rows = vector_search(prompt, top_k=top_k)
                elif mode == "Keyword only":
                    rows = keyword_search(prompt, top_k=top_k)
                else:
                    rows = hybrid_search(
                        prompt,
                        team_filter=team_filter or None,
                        season_filter=season_filter or None,
                        top_k=top_k,
                    )
                answer = _answer_from_rows(prompt, rows)
            st.markdown(answer)
            with st.expander("Retrieved rows"):
                st.dataframe(rows, use_container_width=True)
        except Exception as exc:
            answer = str(exc)
            st.error(answer)

    st.session_state.search_messages.append({"role": "assistant", "content": answer})
