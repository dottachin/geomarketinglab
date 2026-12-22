"""Read queries the app runs on PostGIS (API, MCP tools, map). All of the app's SQL is here.

    active_model, top_cells, area_names, positive_drivers, cell_score, cell_drivers,
    competitors_near, neighbouring_scores, cell_statistics, cell_features, latest_competition,
    map_scores, business_locations, pois, run_analytics_sql
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import text

from geomlab.data.load.sql import CELL_NAME_COLUMNS, engine


def _present_name_columns(con) -> set[str]:
    return {r[0] for r in con.execute(text("""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'serving' AND table_name = 'cells' AND column_name = ANY(:cols)"""),
        {"cols": list(CELL_NAME_COLUMNS)})}


def _name_select(present: set[str], alias: str = "c", cols: tuple[str, ...] = CELL_NAME_COLUMNS) -> str:
    """SELECT fragment for the label columns (NULL for any the schema does not have yet)."""
    return ", ".join(f"{alias}.{c}" if c in present else f"NULL::text AS {c}" for c in cols)


def active_model() -> dict | None:
    """The model whose scores are served: model_version, family, data_date, metrics."""
    with engine("ro").connect() as con:
        row = con.execute(text("SELECT model_version, family, data_date, metrics FROM serving.active_model")).mappings().first()
    return None if row is None else dict(row)


def top_cells(city: str, business_type: str, model_version: str, k: int, *, district: str | None = None,
              max_competitors: int | None = None, min_population: float | None = None,
              exclude_low_confidence: bool = False, opportunity_only: bool = False) -> pd.DataFrame:
    """Best-scoring cells of a city for one business type, with filters, best first."""
    where = ["s.model_version = :mv", "s.city = :city", "s.business_type = :bt"]
    params: dict[str, Any] = {"mv": model_version, "city": city, "bt": business_type, "k": k}
    with engine("ro").connect() as con:
        present = _present_name_columns(con)
        if district:  # matches the arrondissement or, when available, the OSM neighbourhood
            where.append("(c.district ILIKE :district OR c.neighbourhood ILIKE :district)"
                         if "neighbourhood" in present else "c.district ILIKE :district")
            params["district"] = f"%{district}%"
        if max_competitors is not None:
            where.append("s.competitors_catchment <= :maxc")
            params["maxc"] = int(max_competitors)
        if min_population is not None:
            where.append("coalesce(s.pop_catchment, 0) >= :minp")
            params["minp"] = float(min_population)
        if exclude_low_confidence:
            where.append("NOT s.low_confidence")
        if opportunity_only:
            where.append("s.opportunity")
        sql = f"""
            SELECT s.h3_id, c.district, {_name_select(present)}, s.rank AS city_rank, s.final_score,
                   s.suitability, s.saturation, s.n_existing, s.competitors_catchment,
                   s.nearest_competitor_m, s.pop_catchment, s.opportunity, s.low_confidence,
                   s.confidence_reasons, ST_X(c.centroid) AS lon, ST_Y(c.centroid) AS lat
            FROM serving.scores s JOIN serving.cells c ON c.h3_id = s.h3_id
            WHERE {' AND '.join(where)}
            ORDER BY s.final_score DESC LIMIT :k"""
        return pd.read_sql(text(sql), con, params=params)


def area_names(city: str) -> list[str]:
    """Every district and neighbourhood name of a city (for "did you mean" errors)."""
    with engine("ro").connect() as con:
        col = "unnest(ARRAY[district, neighbourhood])" if "neighbourhood" in _present_name_columns(con) else "district"
        return [r[0] for r in con.execute(text(
            f"SELECT DISTINCT n FROM (SELECT {col} AS n FROM serving.cells WHERE city = :c) t "
            "WHERE n IS NOT NULL ORDER BY 1"), {"c": city})]


def positive_drivers(h3_ids: list[str], business_type: str, model_version: str) -> list[tuple[str, str]]:
    """(h3_id, feature) of every positive SHAP driver of the given cells, strongest first."""
    with engine("ro").connect() as con:
        rows = con.execute(text("""
            SELECT h3_id, feature FROM serving.shap_drivers
            WHERE h3_id = ANY(:ids) AND business_type = :bt AND model_version = :mv AND shap > 0
            ORDER BY h3_id, rank"""), {"ids": h3_ids, "bt": business_type, "mv": model_version}).all()
    return [(h, f) for h, f in rows]


def cell_score(h3_id: str, business_type: str, model_version: str) -> dict | None:
    """One cell's score row with its location, labels and the city's number of scored cells."""
    with engine("ro").connect() as con:
        row = con.execute(text(f"""
            SELECT s.*, c.district, {_name_select(_present_name_columns(con))},
                   ST_X(c.centroid) AS lon, ST_Y(c.centroid) AS lat,
                   (SELECT count(*) FROM serving.scores n
                    WHERE n.model_version = s.model_version AND n.city = s.city
                      AND n.business_type = s.business_type) AS n_cells
            FROM serving.scores s JOIN serving.cells c ON c.h3_id = s.h3_id
            WHERE s.h3_id = :h AND s.business_type = :bt AND s.model_version = :mv"""),
            {"h": h3_id, "bt": business_type, "mv": model_version}).mappings().first()
    return None if row is None else dict(row)


def cell_drivers(h3_id: str, business_type: str, model_version: str) -> pd.DataFrame:
    """SHAP drivers of one cell: rank, feature, value, shap."""
    with engine("ro").connect() as con:
        return pd.read_sql(text("""SELECT rank, feature, value, shap FROM serving.shap_drivers
            WHERE h3_id = :h AND business_type = :bt AND model_version = :mv ORDER BY rank"""), con,
            params={"h": h3_id, "bt": business_type, "mv": model_version})


def competitors_near(h3_id: str, business_type: str, radius_m: float, limit: int = 10) -> pd.DataFrame:
    """Existing businesses of a type within ``radius_m`` of a cell centre: name, distance_m."""
    with engine("ro").connect() as con:
        return pd.read_sql(text("""
            SELECT p.name, round(ST_Distance(p.geom::geography, c.centroid::geography)) AS distance_m
            FROM serving.pois p, serving.cells c
            WHERE c.h3_id = :h AND p.city = c.city AND p.category = :bt
              AND ST_DWithin(p.geom::geography, c.centroid::geography, :r)
            ORDER BY distance_m LIMIT :n"""), con, params={"h": h3_id, "bt": business_type, "r": radius_m, "n": limit})


def neighbouring_scores(h3_id: str, business_type: str, model_version: str,
                        radius_m: float = 400, limit: int = 6) -> pd.DataFrame:
    """Best-scoring cells around a cell (excluding it)."""
    with engine("ro").connect() as con:
        labels = _name_select(_present_name_columns(con), cols=("neighbourhood",))
        return pd.read_sql(text(f"""
            SELECT s.h3_id, {labels}, round(s.final_score::numeric, 3) AS final_score, s.rank AS city_rank, s.n_existing
            FROM serving.scores s JOIN serving.cells c ON c.h3_id = s.h3_id
            JOIN serving.cells me ON me.h3_id = :h
            WHERE s.business_type = :bt AND s.model_version = :mv AND s.h3_id <> :h
              AND ST_DWithin(c.centroid::geography, me.centroid::geography, :r)
            ORDER BY s.final_score DESC LIMIT :n"""), con,
            params={"h": h3_id, "bt": business_type, "mv": model_version, "r": radius_m, "n": limit})


def cell_statistics(h3_id: str, columns: list[str]) -> dict | None:
    """Selected gold feature values of one cell; None if the cell or a column is missing."""
    cols = ", ".join(f'"{c}"' for c in columns if c.replace("_", "").isalnum())
    try:
        with engine("ro").connect() as con:
            row = con.execute(text(f"SELECT {cols} FROM gold.cell_features WHERE h3_id = :h"), {"h": h3_id}).mappings().first()
    except Exception:  # noqa: BLE001 - the features table schema may lag behind the requested columns
        return None
    return None if row is None else dict(row)


def cell_features(h3_id: str) -> pd.DataFrame:
    """The full gold feature row of one cell (empty frame if unknown)."""
    with engine("ro").connect() as con:
        return pd.read_sql(text("SELECT * FROM gold.cell_features WHERE h3_id = :h"), con, params={"h": h3_id})


def latest_competition(h3_id: str, business_type: str) -> dict | None:
    """Competition figures of a cell from its most recent score: competitors_catchment,
    pop_catchment, n_existing."""
    with engine("ro").connect() as con:
        row = con.execute(text("""SELECT competitors_catchment, pop_catchment, n_existing FROM serving.scores
            WHERE h3_id = :h AND business_type = :bt ORDER BY scored_at DESC LIMIT 1"""),
            {"h": h3_id, "bt": business_type}).mappings().first()
    return None if row is None else dict(row)


def map_scores(city: str, business_type: str, model_version: str) -> list[dict]:
    """Every scored hexagon of a city for one business type, by rank (map layer)."""
    with engine("ro").connect() as con:
        rows = con.execute(text(f"""
            SELECT s.h3_id, c.district, {_name_select(_present_name_columns(con))},
                   round(s.final_score::numeric, 4) AS final_score,
                   round(s.suitability::numeric, 4) AS suitability, round(s.saturation::numeric, 4) AS saturation,
                   s.rank, s.n_existing, s.competitors_catchment, round(s.pop_catchment::numeric) AS pop_catchment,
                   s.opportunity, s.low_confidence
            FROM serving.scores s JOIN serving.cells c ON c.h3_id = s.h3_id
            WHERE s.model_version = :mv AND s.city = :c AND s.business_type = :bt ORDER BY s.rank"""),
            {"mv": model_version, "c": city, "bt": business_type}).mappings().all()
    return [dict(r) for r in rows]


def business_locations(city: str, business_type: str) -> list[dict]:
    """Existing businesses of one type in a city: name, lon, lat."""
    with engine("ro").connect() as con:
        rows = con.execute(text("""SELECT name, ST_X(geom) AS lon, ST_Y(geom) AS lat FROM serving.pois
            WHERE city = :c AND category = :bt"""), {"c": city, "bt": business_type}).mappings().all()
    return [dict(r) for r in rows]


def pois(city: str) -> list[dict]:
    """Every point of interest of a city: name, role, category, lon, lat."""
    with engine("ro").connect() as con:
        rows = con.execute(text("""
            SELECT name, role, category, round(ST_X(geom)::numeric, 6)::float AS lon,
                   round(ST_Y(geom)::numeric, 6)::float AS lat
            FROM serving.pois WHERE city = :c"""), {"c": city}).mappings().all()
    return [dict(r) for r in rows]


def run_analytics_sql(safe_sql: str) -> pd.DataFrame:
    """Run a SELECT already validated by ``tools.sql_guard`` with the restricted ``sql`` role."""
    with engine("sql").connect() as con:
        return pd.read_sql(text(safe_sql), con)
