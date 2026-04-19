"""Streamlit UI for CricketAdvisor."""
from __future__ import annotations

import streamlit as st

from config import settings_status
from recommend.chain import (
    ask_graph,
    build_balanced_team,
    collaborative_recommendations,
    recommend_similar_players,
)


def _ready() -> bool:
    status = settings_status()
    if not status.neo4j_ready:
        st.warning(
            "Neo4j is not configured. Add NEO4J_URI, NEO4J_USER, and "
            "NEO4J_PASSWORD to .env or Streamlit secrets."
        )
        return False
    if not status.groq_ready:
        st.info("GROQ_API_KEY is not configured. LLM reasoning will use fallback text.")
    return True


def render_advisor() -> None:
    st.header("CricketAdvisor")
    st.caption("KNN similarity, collaborative picks, Louvain communities, and guarded graph Q&A.")

    if not _ready():
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Similar Players", "Collaborative Picks", "Balanced Team", "Graph Q&A"]
    )

    with tab1:
        player = st.text_input("Player name", "MS Dhoni")
        if st.button("Find similar players", type="primary"):
            try:
                rows = recommend_similar_players(player)
                if rows:
                    st.dataframe(rows, use_container_width=True)
                else:
                    st.info("No similar players found. Run recommend/knn.py or check spelling.")
            except Exception as exc:
                st.error(str(exc))

    with tab2:
        player = st.text_input("Seed player", "Virat Kohli", key="collab_player")
        if st.button("Find collaborative recommendations"):
            try:
                rows = collaborative_recommendations(player)
                if rows:
                    st.dataframe(rows, use_container_width=True)
                else:
                    st.info("No collaborative recommendations found.")
            except Exception as exc:
                st.error(str(exc))

    with tab3:
        conditions = st.text_area(
            "Match conditions",
            "Day match at Chepauk, spin-friendly pitch",
        )
        if st.button("Build balanced 11"):
            try:
                with st.spinner("Selecting a community-balanced team..."):
                    result = build_balanced_team(conditions)
                st.subheader("Community data used")
                st.json(result["community_data"])
                st.subheader("Recommended team")
                st.markdown(result["team_recommendation"])
            except Exception as exc:
                st.error(str(exc))

    with tab4:
        question = st.text_input("Ask the graph", "Who took the most wickets in IPL 2023?")
        if st.button("Ask graph"):
            try:
                st.markdown(ask_graph(question))
            except Exception as exc:
                st.error(str(exc))
