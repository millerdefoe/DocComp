import fitz  
import json, os
from typing import List, Dict, Any
from tqdm import tqdm

def load_pdf(path: str) -> List[str]:
    doc = fitz.open(path)
    pages = []
    for i, p in enumerate(doc):
        text = p.get_text("text")
        pages.append(text)
    return pages

def chunk_text(
    pages: List[str],
    doc_tag: str,
    window_chars: int = 1200,
    overlap: int = 200,
):

    window_chars = max(1, int(window_chars))
    overlap = max(0, int(overlap))
    if overlap >= window_chars:
        overlap = window_chars // 5
    stride = window_chars - overlap

    chunks: List[Dict[str, Any]] = []
    for page_num, page_text in enumerate(pages, start=1):
        t = page_text or ""
        L = len(t)
        if L == 0:
            continue

        start = 0
        while start < L:
            end = min(L, start + window_chars)
            chunk = t[start:end]
            chunks.append({"text": chunk, "meta": {"doc": doc_tag, "page": page_num}})
            if end >= L:        
                break
            start += stride

    return chunks


def save_jsonl(recs: List[Dict[str, Any]], out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


