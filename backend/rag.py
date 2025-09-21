# rag.py
import os
import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SANITY_PROJECT_ID = os.getenv("SANITY_PROJECT_ID")
SANITY_DATASET = os.getenv("SANITY_DATASET", "production")
SANITY_TOKEN = os.getenv("SANITY_API_TOKEN")

OPENAI_EMBED_MODEL = "text-embedding-3-small"

# 1) GROQ fetch helper
async def fetch_sanity_docs(groq_query: str):
    """
    Example GROQ query: '*[_type == "docType"]{_id, title, body}'
    """
    if not SANITY_PROJECT_ID:
        return []

    url = f"https://{SANITY_PROJECT_ID}.api.sanity.io/v1/data/query/{SANITY_DATASET}"
    params = {"query": groq_query}
    headers = {}
    if SANITY_TOKEN:
        headers["Authorization"] = f"Bearer {SANITY_TOKEN}"
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(url, params=params, headers=headers)
        r.raise_for_status()
        j = r.json()
        return j.get("result", [])

# 2) OpenAI embedding call via HTTPX
async def get_embedding(text: str):
    import httpx
    url = "https://api.openai.com/v1/embeddings"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    payload = {"input": text, "model": OPENAI_EMBED_MODEL}
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(url, json=payload, headers=headers)
        r.raise_for_status()
        j = r.json()
        return j["data"][0]["embedding"]

# 3) simple cosine similarity ranking
def cosine_sim(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# 4) get_relevant_docs: fetch sanity docs, compute embeddings, rank
async def get_relevant_docs(query: str, sanity_groq_query: str = '*[_type == "doc"]{_id, title, body}', top_k=3):
    docs = await fetch_sanity_docs(sanity_groq_query)
    if not docs:
        return []

    # compute embeddings: get embedding for query & for each doc's text (title+body)
    q_emb = await get_embedding(query)
    scored = []
    for d in docs:
        text = (d.get("title") or "") + "\n" + (d.get("body") or "")
        emb = await get_embedding(text)
        score = cosine_sim(q_emb, emb)
        scored.append({"doc": d, "score": score, "text": text})
    scored = sorted(scored, key=lambda x: x["score"], reverse=True)[:top_k]
    return scored

