"""pgvector document store for RAG (tables ``rag.documents`` and ``rag.chunks``).

Writes (owner role): known_documents, replace_document, delete_document
Reads (read-only role): dense_search, keyword_search, chunks_by_id
"""

from __future__ import annotations

from sqlalchemy import text

from geomlab.data.load.sql import engine


def _vector(values) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in values) + "]"


def _filters(city: str | None, doc_type: str | None, year: int | None) -> tuple[str, dict]:
    where, params = [], {}
    if city:
        where.append("(d.city IS NULL OR d.city = :city)")
        params["city"] = city
    if doc_type:
        where.append("d.doc_type = :doc_type")
        params["doc_type"] = doc_type
    if year:
        where.append("(d.year IS NULL OR d.year = :year)")
        params["year"] = int(year)
    return (" AND " + " AND ".join(where)) if where else "", params


# ----------------------------------------------------------------------------- writes
def known_documents() -> dict[str, str]:
    """{doc_id: sha256} of every indexed document."""
    with engine().connect() as con:
        return dict(con.execute(text("SELECT doc_id, sha256 FROM rag.documents")).all())


def replace_document(doc: dict, chunks: list[dict], vectors: list) -> None:
    """(Re)index one document. ``doc`` has the rag.documents columns; each chunk has
    ``page``, ``section``, ``content``; ``vectors`` holds one embedding per chunk."""
    with engine().begin() as con:
        con.execute(text("DELETE FROM rag.documents WHERE doc_id = :d"), {"d": doc["doc_id"]})
        con.execute(text("""INSERT INTO rag.documents (doc_id, title, source_path, sha256, doc_type, city, year, lang, n_pages)
            VALUES (:doc_id, :title, :source_path, :sha256, :doc_type, :city, :year, :lang, :n_pages)"""), doc)
        if chunks:
            con.execute(text("""INSERT INTO rag.chunks (doc_id, page, section, content, embedding)
                VALUES (:d, :p, :s, :c, CAST(:e AS vector))"""),
                [{"d": doc["doc_id"], "p": c["page"], "s": c["section"], "c": c["content"], "e": _vector(v)}
                 for c, v in zip(chunks, vectors, strict=True)])


def delete_document(doc_id: str) -> None:
    with engine().begin() as con:
        con.execute(text("DELETE FROM rag.documents WHERE doc_id = :d"), {"d": doc_id})


# ----------------------------------------------------------------------------- reads
def dense_search(vector, n: int, city: str | None = None, doc_type: str | None = None,
                 year: int | None = None) -> list[tuple[int, float]]:
    """(chunk_id, cosine similarity) of the ``n`` nearest chunks."""
    flt, params = _filters(city, doc_type, year)
    with engine("ro").connect() as con:
        rows = con.execute(text(f"""
            SELECT c.chunk_id, 1 - (c.embedding <=> CAST(:v AS vector)) AS sim
            FROM rag.chunks c JOIN rag.documents d USING (doc_id)
            WHERE true {flt} ORDER BY c.embedding <=> CAST(:v AS vector) LIMIT :n"""),
            params | {"v": _vector(vector), "n": n}).all()
    return [(r.chunk_id, float(r.sim)) for r in rows]


def keyword_search(query: str, n: int, city: str | None = None, doc_type: str | None = None,
                   year: int | None = None) -> list[int]:
    """chunk_ids of the ``n`` best full-text matches (ts_rank_cd)."""
    flt, params = _filters(city, doc_type, year)
    with engine("ro").connect() as con:
        rows = con.execute(text(f"""
            SELECT c.chunk_id FROM rag.chunks c JOIN rag.documents d USING (doc_id),
                 websearch_to_tsquery('simple', :q) q
            WHERE c.tsv @@ q {flt} ORDER BY ts_rank_cd(c.tsv, q) DESC LIMIT :n"""),
            params | {"q": query, "n": n}).all()
    return [r.chunk_id for r in rows]


def chunks_by_id(chunk_ids: list[int], vector) -> list[dict]:
    """Chunk text and document metadata, with the similarity to ``vector``."""
    with engine("ro").connect() as con:
        rows = con.execute(text("""
            SELECT c.chunk_id, c.page, c.section, c.content, d.title, d.source_path, d.doc_type, d.city, d.year,
                   1 - (c.embedding <=> CAST(:v AS vector)) AS sim
            FROM rag.chunks c JOIN rag.documents d USING (doc_id) WHERE c.chunk_id = ANY(:ids)"""),
            {"ids": chunk_ids, "v": _vector(vector)}).mappings().all()
    return [dict(r) for r in rows]
