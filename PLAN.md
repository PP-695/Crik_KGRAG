# CricketMind - IPL Intelligence Hub

## Corrected Coding-Agent Implementation Plan

This repository is implemented at the repo root. Do not create a nested
`cricketmind/` directory.

## What We Are Building

CricketMind is a two-module IPL intelligence app backed by a Neo4j knowledge
graph:

| Module | Name | Purpose |
| --- | --- | --- |
| 1 | CricketSearch | Vector, keyword, hybrid, and graph search over IPL players/matches |
| 2 | CricketAdvisor | Similar players, collaborative picks, community-aware team suggestions, safe graph Q&A |
| 3 | Deployment | Streamlit Community Cloud using free-tier services |

Infrastructure target: Neo4j AuraDB Free, Groq Free tier, local
sentence-transformers embeddings, and Streamlit Community Cloud.

## Project Layout

```text
PLAN.md
README.md
requirements.txt
.env.example
.gitignore
config.py
app.py
.streamlit/config.toml
data/download_cricsheet.py
data/parse_matches.py
graph/schema.cypher
graph/verify.cypher
graph/loader.py
embeddings/generate.py
search/retriever.py
search/pipeline.py
search/chatbot.py
recommend/knn.py
recommend/community.py
recommend/chain.py
recommend/graph_builder.py
recommend/advisor.py
docs/cloud_comparison.md
```

## Implementation Decisions

- Use direct Neo4j retrieval as the reliable application path.
- Keep Haystack integration isolated in `search/pipeline.py` using
  `neo4j_haystack` imports. If package APIs change, the Streamlit app still
  works via `search/retriever.py`.
- Only `app.py` calls `st.set_page_config()`.
- `search/chatbot.py` exposes `render_chatbot()` and performs no top-level UI
  work.
- Vector mode calls `vector_search()`, hybrid mode calls `hybrid_search()`, and
  graph mode uses explicit named read-only queries.
- Do not expose arbitrary write-capable generated Cypher. Graph Q&A uses a
  read-only guard and predefined Cypher patterns where possible.
- Keep the graph within AuraDB Free by loading match-level aggregates, not
  delivery-level nodes.

## Data And Graph Rules

- Wides and no-balls do not count as legal bowling balls.
- Wides and no-balls do not count as balls faced.
- Bowler wickets are credited only for bowler-credit dismissal kinds.
- No-result and tied matches are loaded without creating fake winner nodes.
- Synthetic `PICKED` edges are idempotent by `(user_id, player, match_day)`.

## Run Order

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Fill `.env` with Neo4j Aura and Groq values, then run:

```bash
python data/download_cricsheet.py
python data/parse_matches.py
python graph/loader.py
python embeddings/generate.py
python recommend/knn.py
python recommend/community.py
python recommend/graph_builder.py
streamlit run app.py
```

## Verification

- `python -m py_compile app.py config.py data/download_cricsheet.py data/parse_matches.py graph/loader.py embeddings/generate.py search/retriever.py search/pipeline.py search/chatbot.py recommend/knn.py recommend/community.py recommend/chain.py recommend/graph_builder.py recommend/advisor.py`
- Processed CSVs exist under `data/processed/`.
- `graph/verify.cypher` returns non-empty node and relationship counts.
- CricketSearch vector, hybrid, and graph modes show useful results.
- CricketAdvisor similar-player, collaborative, team-builder, and graph-Q&A
  tabs either work or show actionable setup guidance.

## Deployment

Use Streamlit Community Cloud with `app.py` as the entry point. Configure
secrets matching `.env.example`. Groq limits vary by account, model, and plan;
check the Groq console for exact current limits.
