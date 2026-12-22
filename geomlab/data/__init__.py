"""All data handling, grouped by pipeline stage. The rest of the app uses it; nothing else
reads or writes storage.

    extract/     download raw data from the sources into bronze, one file per source
                 (osm.py, gee.py, hcp.py, boundaries.py; http.py is the shared downloader)
    clean/       bronze → clean silver tables, one file per source
                 (grid.py, osm.py, gee.py, hcp.py, names.py)
    features/    silver → per-cell feature families → gold model inputs (dbt + quality gate)
    load/        warehouse.py  DuckDB + dbt
                 sql.py        PostgreSQL connections, schema, loading the serving tables
                 queries.py    the read queries the app runs (API, MCP tools, map)
                 documents.py  pgvector store for the RAG documents
    storage.py   the lake: raw files (bronze) and named tables (silver/gold)

Training and scoring live in ``geomlab.ml`` and read their inputs through ``storage``.
"""
