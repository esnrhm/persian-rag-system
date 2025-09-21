from __future__ import annotations
import json, re, asyncio
from typing import List, Dict, AsyncIterator

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

# -------------------------
# Load config
# -------------------------
CFG_PATH = "config.json"
with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = json.load(f)

OLLAMA_HOST   = CFG.get("ollama_host", "http://localhost:11433").rstrip("/")
EMBED_MODEL   = CFG.get("embed_model", "nomic-embed-text")
GEN_MODEL     = CFG.get("gen_model", "llama3:8b")
QDRANT_HOST   = CFG.get("qdrant_host", "localhost")
QDRANT_PORT   = CFG.get("qdrant_port", 6333)
COLLECTION    = CFG.get("collection", "books")
TOP_K         = CFG.get("top_k", 8)
TEMPERATURE   = CFG.get("temperature", 0.0)
MAX_NEW_TOK   = CFG.get("max_new_tokens", 600)

# -------------------------
# Tiny FA utils (Persian normalize)
# -------------------------
_ARABIC_YEH = "ي"; _PERSIAN_YEH = "ی"
_ARABIC_KEH = "ك"; _PERSIAN_KEH = "ک"

def normalize_persian(s: str) -> str:
    s = s.replace(_ARABIC_YEH, _PERSIAN_YEH).replace(_ARABIC_KEH, _PERSIAN_KEH)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# -------------------------
# Ollama clients
# -------------------------
def ollama_embed(texts: List[str]) -> List[List[float]]:
    r = requests.post(
        f"{OLLAMA_HOST}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=300,
    )
    if r.status_code == 404:
        raise HTTPException(500, "Ollama /api/embed not found (check version/port).")
    r.raise_for_status()
    j = r.json()
    if "embeddings" not in j:
        raise HTTPException(500, f"Unexpected embed response: {j}")
    return j["embeddings"]

def ollama_generate(prompt: str, temperature: float = TEMPERATURE, max_new_tokens: int = MAX_NEW_TOK) -> str:
    r = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": GEN_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_new_tokens},
        },
        timeout=900,
    )
    r.raise_for_status()
    return r.json()["response"]

def ollama_stream(prompt: str, temperature: float = TEMPERATURE, max_new_tokens: int = MAX_NEW_TOK) -> AsyncIterator[str]:
    """
    Async generator that yields chunks from Ollama /api/generate with stream=true.
    We'll wrap requests in a thread to avoid blocking.
    """
    def _req():
        with requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": GEN_MODEL,
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": temperature, "num_predict": max_new_tokens},
            },
            timeout=900, stream=True,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                # each line is a json object: {"response":"...", "done":false|true, ...}
                try:
                    data = json.loads(line)
                    yield data.get("response","")
                    if data.get("done"):
                        break
                except Exception:
                    # if a non-json line appears, ignore
                    continue

    async def _agen():
        for chunk in _req():
            yield chunk
            await asyncio.sleep(0)  # yield control

    return _agen()

# -------------------------
# Qdrant retrieval (query_points)
# -------------------------
qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

def retrieve(book_id: str, query_vec: List[float], top_k: int = TOP_K) -> List[Dict]:
    res = qdrant.query_points(
        collection_name=COLLECTION,
        query=query_vec,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
        query_filter=Filter(must=[FieldCondition(key="book_id", match=MatchValue(value=book_id))]),
    )
    out = []
    for pt in res.points:
        payload = pt.payload or {}
        out.append({
            "text": payload.get("text", ""),
            "page": payload.get("page", -1),
            "score": pt.score,
        })
    return out

# -------------------------
# Prompting
# -------------------------
SYSTEM_PROMPT = (
    "تو یک دستیار دقیق هستی. فقط از قطعات داده‌شده استفاده کن. "
    "اگر قطعات شواهد کافی دارند، پاسخ کوتاه و مستقیم بده و در پایان citation بده. "
    "فقط اگر هیچ قطعه‌ای شواهد کافی نداشت بنویس: «در کتاب موجود نیست»."
)

def build_prompt(question: str, contexts: List[Dict]) -> str:
    if not contexts:
        return f"<SYSTEM>\n{SYSTEM_PROMPT}\n</SYSTEM>\n\nپرسش: {question}\n\nقطعات:\n(هیچ)\n\nپاسخ:"
    ctx_block = "\n\n".join([f"[{i+1}] (page {c['page']})\n{c['text']}" for i, c in enumerate(contexts)])
    guidance = (
        "راهنما:\n"
        "1) اگر نام/تعریف/عدد صریحاً در قطعات وجود دارد، همان را کوتاه پاسخ بده.\n"
        "2) فقط در صورت نبود شواهد، بنویس «در کتاب موجود نیست».\n"
    )
    return (
        f"<SYSTEM>\n{SYSTEM_PROMPT}\n</SYSTEM>\n\n"
        f"{guidance}\n"
        f"پرسش: {question}\n\n"
        f"قطعات:\n{ctx_block}\n\n"
        f"پاسخ:"
    )

# -------------------------
# FastAPI app
# -------------------------
app = FastAPI(title="RAG over Ollama + Qdrant", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

class AskIn(BaseModel):
    id: str
    question: str

class AskOut(BaseModel):
    answer: str
    citations: List[str]
    hits: int

@app.post("/ask", response_model=AskOut)
def ask(payload: AskIn):
    book_id = payload.id
    question = normalize_persian(payload.question)

    # 1) embed query
    try:
        qvec = ollama_embed([question])[0]
    except Exception as e:
        raise HTTPException(500, f"Embedding error: {e}")

    # 2) retrieve
    try:
        ctxs = retrieve(book_id, qvec, TOP_K)
    except Exception as e:
        raise HTTPException(500, f"Qdrant query error: {e}")

    # 3) build + generate
    prompt = build_prompt(question, ctxs)
    try:
        answer = ollama_generate(prompt, temperature=TEMPERATURE, max_new_tokens=MAX_NEW_TOK).strip()
    except Exception as e:
        raise HTTPException(500, f"Generation error: {e}")

    citations = [f"[page {c['page']}]" for c in ctxs]
    return AskOut(answer=answer, citations=citations, hits=len(ctxs))

@app.post("/ask/stream")
async def ask_stream(payload: AskIn):
    """
    Streams model output as text/plain (chunked). Returns citations in headers
    after completion is not trivial, so we keep /ask for structured JSON.
    """
    book_id = payload.id
    question = normalize_persian(payload.question)

    try:
        qvec = ollama_embed([question])[0]
        ctxs = retrieve(book_id, qvec, TOP_K)
    except Exception as e:
        raise HTTPException(500, f"Preparation error: {e}")

    prompt = build_prompt(question, ctxs)

    async def gen():
        async for chunk in ollama_stream(prompt, temperature=TEMPERATURE, max_new_tokens=MAX_NEW_TOK):
            yield chunk

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")

@app.get("/health")
def health():
    try:
        rv = requests.get(f"{OLLAMA_HOST}/api/version", timeout=3).status_code == 200
    except Exception:
        rv = False
    try:
        qdrant.get_collections()
        qv = True
    except Exception:
        qv = False
    return {"ollama": rv, "qdrant": qv, "collection": COLLECTION}
