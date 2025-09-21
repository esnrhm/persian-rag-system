# ingest_book.py
from __future__ import annotations
import os, json, argparse, uuid
from typing import List, Dict
import fitz  # PyMuPDF
from ebooklib import epub
from docx import Document as DocxDocument
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
from rag_utils import normalize_persian, paragraph_chunk, OllamaClient
from tqdm import tqdm

# ---- extractors

def extract_pdf(path: str) -> List[Dict]:
    """Return list of {page:int, text:str}."""
    out = []
    doc = fitz.open(path)
    for i, page in enumerate(doc):
        txt = page.get_text("text")
        if txt and txt.strip():
            out.append({"page": i + 1, "text": txt})
    return out

def extract_epub(path: str) -> List[Dict]:
    book = epub.read_epub(path)
    out = []
    page = 0
    for item in book.get_items():
        if item.get_type() == epub.ITEM_DOCUMENT:
            try:
                txt = item.get_body_content().decode("utf-8", errors="ignore")
            except Exception:
                continue
            # strip tags
            import re
            txt = re.sub(r"<[^>]+>", "\n", txt)
            txt = re.sub(r"\n{2,}", "\n\n", txt)
            page += 1
            out.append({"page": page, "text": txt})
    return out

def extract_docx(path: str) -> List[Dict]:
    doc = DocxDocument(path)
    paras = [p.text for p in doc.paragraphs]
    text = "\n".join(paras)
    return [{"page": 1, "text": text}]

def extract_txt(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"page": 1, "text": text}]

EXT_FUNCS = {
    ".pdf": extract_pdf,
    ".epub": extract_epub,
    ".docx": extract_docx,
    ".txt": extract_txt,
}

# ---- main ingest

def ensure_collection(qc: QdrantClient, name: str, dim: int):
    existing = [c.name for c in qc.get_collections().collections]
    if name in existing:
        return
    qc.recreate_collection(
        collection_name=name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )


def upsert_chunks(
    qc: QdrantClient,
    collection: str,
    book_id: str,
    chunks: List[str],
    pages: List[int],
    meta_common: Dict,
    embeddings: List[List[float]],
):
    points = []
    for i, (ch, page, vec) in enumerate(zip(chunks, pages, embeddings)):
        pid = str(uuid.uuid4())
        payload = {**meta_common, "page": int(page), "chunk_index": i, "book_id": book_id}
        points.append(PointStruct(id=pid, vector=vec, payload={"text": ch, **payload}))
    # batch write
    for i in range(0, len(points), 512):
        qc.upsert(collection_name=collection, points=points[i:i+512])


def run(args):
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ollama = OllamaClient(cfg["ollama_host"], cfg["embed_model"], cfg["gen_model"])
    qc = QdrantClient(host=cfg["qdrant_host"], port=cfg["qdrant_port"])

    # 1) extract
    ext = os.path.splitext(args.input)[1].lower()
    if ext not in EXT_FUNCS:
        raise SystemExit(f"Unsupported format: {ext}")
    pages = EXT_FUNCS[ext](args.input)

    # 2) normalize & chunk per page
    all_chunks, all_pages = [], []
    for p in pages:
        text = normalize_persian(p["text"])
        chunks = paragraph_chunk(text, cfg["chunk_max_chars"], cfg["chunk_overlap_chars"])
        all_chunks.extend(chunks)
        all_pages.extend([p["page"]] * len(chunks))

    if not all_chunks:
        raise SystemExit("No text extracted.")

    # 3) embed (first chunk to determine dim)
    sample_vec = ollama.embed([all_chunks[0]])[0]
    ensure_collection(qc, cfg["collection"], dim=len(sample_vec))

    # embed the rest (including first again for simplicity)
    embeddings = [sample_vec] + ollama.embed(all_chunks[1:]) if len(all_chunks) > 1 else [sample_vec]

    # 4) upsert
    meta_common = {"title": args.title, "lang": args.lang}
    upsert_chunks(qc, cfg["collection"], args.book_id, all_chunks, all_pages, meta_common, embeddings)
    print(f"Ingest finished. Chunks: {len(all_chunks)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to book: .pdf/.epub/.docx/.txt")
    ap.add_argument("--book-id", required=True, help="slug/id for this book")
    ap.add_argument("--title", required=True, help="book title")
    ap.add_argument("--lang", default="fa")
    ap.add_argument("--config", default="config.json")
    args = ap.parse_args()
    run(args)