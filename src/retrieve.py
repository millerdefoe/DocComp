import json, os
from typing import List, Dict, Any, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm


from sentence_transformers import SentenceTransformer
import faiss

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def build_bm25(chunks: List[Dict[str, Any]]):
    corpus = [c["text"] for c in chunks]
    tokenized = [doc.split() for doc in corpus]
    return BM25Okapi(tokenized), tokenized

def embed_chunks(model_name: str, texts: List[str], batch_size=64) -> np.ndarray:
    m = SentenceTransformer(model_name)
    embs = m.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    return embs

def build_faiss(embs: np.ndarray):
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    return index

def retrieve(query: str, chunks: List[Dict[str, Any]], k=12, k2=6,
             emb_model="intfloat/e5-base-v2") -> List[Dict[str, Any]]:
    bm25, tokenized = build_bm25(chunks)
    scores = bm25.get_scores(query.split())
    top_idx = np.argsort(scores)[::-1][:max(k*4, k)]

    candidates = [chunks[i] for i in top_idx]

    texts = [c["text"] for c in candidates]
    embs = embed_chunks(emb_model, texts)
    q_model = SentenceTransformer(emb_model)
    q_vec = q_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = embs @ q_vec
    order = np.argsort(sims)[::-1][:k2]
    reranked = [candidates[i] for i in order]
    return reranked
