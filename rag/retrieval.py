"""Retrieval strategies, from simplest to strongest.

- dense:  vector search only (the original pipeline).
- hybrid: vector search and BM25 keyword search, merged with reciprocal rank fusion.
          Keywords catch exact terms the embedding blurs, like "Huber", "k_adap" or "0.954".
- rerank: hybrid candidates re-scored by a cross-encoder that reads the question and each chunk
          together, which is slower but judges relevance far better than either list alone.

With dedupe on, a chunk that is nearly identical to one already chosen (the same slide in two
decks) is skipped, so restatements cannot fill every slot.
"""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from . import store

MODES = ("dense", "hybrid", "rerank")
CANDIDATES = 20          # how many chunks each list contributes before fusion and reranking
RRF_K = 60               # standard reciprocal rank fusion constant
DUPLICATE_SIMILARITY = 0.92
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?")
_corpus = None
_corpus_key = None
_reranker = None


def tokenize(text: str) -> list[str]:
    """Lowercased words and numbers, keeping decimals and percentages whole ("0.954", "54.1%")."""
    return _TOKEN.findall(text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Merges ranked id lists: each id scores sum(1 / (k + rank)) over the lists it appears in."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def drop_near_duplicates(ranked_ids: list[str], vectors: dict[str, np.ndarray], top_k: int,
                         threshold: float = DUPLICATE_SIMILARITY) -> list[str]:
    """Walks the ranking and keeps a chunk only if it is not nearly identical to one already kept."""
    kept: list[str] = []
    for cid in ranked_ids:
        v = vectors[cid]
        if all(float(np.dot(v, vectors[k])) < threshold for k in kept):
            kept.append(cid)
        if len(kept) == top_k:
            break
    return kept


def _corpus_for(collection):
    """Every chunk with its text, metadata, vector and a BM25 index, cached per index."""
    global _corpus, _corpus_key
    key = (str(store.DB_DIR), collection.count())
    if _corpus is None or _corpus_key != key:
        data = collection.get(include=["documents", "metadatas", "embeddings"])
        ids = data["ids"]
        _corpus = {
            "ids": ids,
            "text": dict(zip(ids, data["documents"])),
            "meta": dict(zip(ids, data["metadatas"])),
            "vec": {cid: np.asarray(v, dtype=np.float32) for cid, v in zip(ids, data["embeddings"])},
            "bm25": BM25Okapi([tokenize(t) for t in data["documents"]]),
        }
        _corpus_key = key
    return _corpus


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL_NAME)
    return _reranker


def retrieve(question: str, top_k: int = 5, mode: str = "dense", dedupe: bool = False) -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"Unknown retrieval mode '{mode}'. Choose from {MODES}.")
    collection = store.get_collection()
    corpus = _corpus_for(collection)
    query_vec = np.asarray(store.embed([question])[0], dtype=np.float32)
    pool = max(CANDIDATES, top_k)

    dense = collection.query(query_embeddings=[query_vec.tolist()], n_results=min(pool, len(corpus["ids"])))["ids"][0]
    if mode == "dense":
        ranked = dense
    else:
        bm25_scores = corpus["bm25"].get_scores(tokenize(question))
        keyword = [corpus["ids"][i] for i in np.argsort(-bm25_scores)[:pool]]
        ranked = reciprocal_rank_fusion([dense, keyword])
        if mode == "rerank":
            candidates = ranked[:pool]
            scores = _get_reranker().predict([(question, corpus["text"][cid]) for cid in candidates])
            ranked = [cid for _, cid in sorted(zip(scores, candidates), key=lambda p: -p[0])]

    chosen = drop_near_duplicates(ranked, corpus["vec"], top_k) if dedupe else ranked[:top_k]
    return [
        {
            "id": cid,
            "text": corpus["text"][cid],
            "source": corpus["meta"][cid]["source"],
            "loc": corpus["meta"][cid]["loc"],
            "distance": round(1.0 - float(np.dot(query_vec, corpus["vec"][cid])), 6),
        }
        for cid in chosen
    ]
