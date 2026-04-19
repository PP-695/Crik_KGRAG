# CricketMind

CricketMind is an IPL intelligence app backed by Neo4j. It has two Streamlit
modules:

- **CricketSearch**: vector, hybrid, keyword, and graph search over IPL data.
- **CricketAdvisor**: similar-player recommendations, collaborative fantasy
  picks, Louvain communities, and guarded graph Q&A.

The implementation is designed for zero-cost infrastructure: Neo4j AuraDB Free,
Groq Free tier, local sentence-transformers embeddings, and Streamlit Community
Cloud.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill `.env`:

```text
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-aura-password
NEO4J_DATABASE=neo4j
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_BASE_URL=https://api.groq.com/openai/v1
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIM=384
```

## Build The Data

```powershell
python data/download_cricsheet.py
python data/parse_matches.py
python graph/loader.py
python embeddings/generate.py
python recommend/knn.py
python recommend/community.py
python recommend/graph_builder.py
```

`graph/loader.py` applies `graph/schema.cypher` before loading data. It is safe
to re-run because nodes and relationships are merged idempotently.

## Run

```powershell
streamlit run app.py
```

## Verification

```powershell
python -m py_compile app.py config.py data/download_cricsheet.py data/parse_matches.py graph/loader.py embeddings/generate.py search/retriever.py search/pipeline.py search/chatbot.py recommend/knn.py recommend/community.py recommend/chain.py recommend/graph_builder.py recommend/advisor.py
```

After the graph is loaded, run the queries in `graph/verify.cypher` in Neo4j
Browser or Aura Query.

## Streamlit Community Cloud

1. Push the repo to GitHub.
2. Create a new Streamlit app with entry point `app.py`.
3. Add the same keys from `.env.example` under app secrets.
4. Deploy.

Groq Free tier limits vary by account, model, and date. Check the Groq console
for your exact RPM, RPD, TPM, and TPD limits.

## Haystack Note

The app path uses direct Neo4j retrieval for reliability. `search/pipeline.py`
keeps an optional Haystack 2 integration isolated behind `neo4j_haystack`
imports. If a future `neo4j-haystack` release changes constructor arguments,
CricketSearch still works through `search/retriever.py`.
