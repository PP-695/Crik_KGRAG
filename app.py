"""CricketMind Streamlit entry point."""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="CricketMind",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    with st.sidebar:
        st.title("CricketMind")
        st.caption("IPL Intelligence Hub")
        st.divider()
        module = st.radio(
            "Module",
            ["CricketSearch", "CricketAdvisor"],
            captions=[
                "Vector, keyword, hybrid, and graph search",
                "Similarity, communities, and safe graph Q&A",
            ],
        )
        st.divider()
        st.caption("Neo4j Aura Free | Groq | Streamlit | sentence-transformers")

    if module == "CricketSearch":
        from search.chatbot import render_chatbot

        render_chatbot()
    else:
        from recommend.advisor import render_advisor

        render_advisor()


if __name__ == "__main__":
    main()
