"""Hybrid retrieval (doc §7.2): PostgreSQL full-text (BM25-like ts_rank) + pgvector cosine,
fused with Reciprocal Rank Fusion, optional cross-encoder reranking (bge-reranker), and
metadata filters (city, document type, year). Low top similarity → ``low_confidence``.
"""

from __future__ import annotations

from functools import lru_cache

from geomlab.data.load import documents
from geomlab.genai.embeddings import get_embedder
from geomlab.settings import get_settings

RRF_K = 60
CANDIDATES = 30


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for pos, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + pos + 1)
    return scores


@lru_cache(maxsize=1)
def _reranker():
    name = get_settings().reranker_model
    if not name:
        return None
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


def hybrid_search(query: str, k: int = 5, city: str | None = None, doc_type: str | None = None,
                  year: int | None = None) -> tuple[list[dict], bool]:
    vec = get_embedder().embed([query], is_query=True)[0]
    dense = documents.dense_search(vec, CANDIDATES, city, doc_type, year)
    sparse = documents.keyword_search(query, CANDIDATES, city, doc_type, year)
    sims = dict(dense)
    fused = rrf([[cid for cid, _ in dense], sparse])
    ids = sorted(fused, key=fused.get, reverse=True)[: max(k * 3, k)]
    if not ids:
        return [], True
    rows = documents.chunks_by_id(ids, vec)
    by_id = {r["chunk_id"]: r for r in rows}
    ordered = [by_id[i] for i in ids if i in by_id]
    rr = _reranker()
    if rr is not None and ordered:
        scores = rr.predict([(query, r["content"]) for r in ordered])
        for r, s in zip(ordered, scores, strict=True):
            r["rerank"] = float(s)
        ordered.sort(key=lambda r: r["rerank"], reverse=True)
    hits = [{"document": r["title"], "source_path": r["source_path"], "page": r["page"], "section": r["section"],
             "doc_type": r["doc_type"], "city": r["city"], "year": r["year"],
             "similarity": round(float(r["sim"]), 3), "text": r["content"]} for r in ordered[:k]]
    top = max((sims.get(r["chunk_id"], r["sim"]) for r in ordered[:k]), default=0.0)
    return hits, bool(top < get_settings().rag_min_similarity)
