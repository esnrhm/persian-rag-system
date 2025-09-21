from __future__ import annotations
import re, json, uuid, math
from typing import List, Dict, Iterable, Tuple, Optional
import requests
from tqdm import tqdm

# ---- Normalization for Persian text (basic)
_ARABIC_YEH = "ي"
_PERSIAN_YEH = "ی"
_ARABIC_KEHEH = "ك"
_PERSIAN_KEHEH = "ک"

def normalize_persian(s: str) -> str:
    s = s.replace(_ARABIC_YEH, _PERSIAN_YEH).replace(_ARABIC_KEHEH, _PERSIAN_KEHEH)
    # unify digits (optional):
    # s = re.sub(r"[۰-۹]", lambda m: str(ord(m.group(0)) - ord("۰")), s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ---- Paragraph-aware chunking

def paragraph_chunk(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if not buf:
            buf = p
        elif len(buf) + 2 + len(p) <= max_chars:
            buf += "\n\n" + p
        else:
            if buf:
                chunks.append(buf)
            # If paragraph too large, hard-wrap it
            if len(p) <= max_chars:
                buf = p
            else:
                i = 0
                while i < len(p):
                    j = min(len(p), i + max_chars)
                    chunks.append(p[i:j])
                    i = max(0, j - overlap)
                buf = ""
    if buf:
        chunks.append(buf)

    # add overlap (simple char-based)
    if overlap > 0 and chunks:
        with_ol = []
        for i, ch in enumerate(chunks):
            prefix = chunks[i-1][-overlap:] if i > 0 else ""
            with_ol.append((prefix + ch) if prefix else ch)
        chunks = with_ol
    return chunks

# ---- Ollama API

class OllamaClient:
    def __init__(self, host: str, embed_model: str, gen_model: str):
        self.host = host.rstrip("/")
        self.embed_model = embed_model
        self.gen_model = gen_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        r = requests.post(
            f"{self.host}/api/embed",
            json={"model": self.embed_model, "input": texts},
            timeout=300,
        )
        r.raise_for_status()
        j = r.json()
        if "embeddings" not in j:
            raise RuntimeError(f"Unexpected response from Ollama /api/embed: {j}")
        return j["embeddings"]


    def generate(self, prompt: str, temperature: float = 0.2, max_new_tokens: int = 600) -> str:
        r = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.gen_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_new_tokens},
            },
            timeout=900,
        )
        r.raise_for_status()
        return r.json()["response"]