"""The tool layer (doc §7.3–7.5): one implementation, exposed by FastAPI and the MCP server.

Rules from doc §7.4.2 implemented here, not left to the prompt:
  * numbers only come from these functions (scores, ranks, statistics);
  * every response carries ``model_version`` and ``data_date``;
  * explanations are returned with scores (SHAP drivers, competitors, neighbours);
  * uncertainty is exposed (``low_confidence`` + reasons, low retrieval similarity);
  * model evidence (``evidence: model``) and document evidence (``evidence: document``)
    are returned in separate shapes so they are cited separately;
  * inputs are validated against the allow-lists (cities, business types, features);
    invalid values raise ToolInputError listing the valid values.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from geomlab.config import business_types, cities, get_business_type
from geomlab.data.features.dictionary import describe, feature_dictionary
from geomlab.data.load import queries
from geomlab.tools import sql_guard

MAX_K = 50
KEY_STATS = ["pop_cell", "pop_1km", "walk_pop_10min", "att_total_1000m", "nightlight_mean",
             "builtup_ratio", "intersection_density_km2", "dist_main_road_m", "hcp_share_15_34",
             "hcp_employment_rate"]


class ToolInputError(ValueError):
    def __init__(self, message: str, field: str | None = None, valid: list[str] | None = None):
        super().__init__(message)
        self.field, self.valid = field, valid

    def to_dict(self) -> dict:
        return {"error": str(self), "field": self.field, "valid_values": self.valid}


class NotReadyError(RuntimeError):
    """No active model / no scores yet."""


# ----------------------------------------------------------------------------- validation
def _city(city: str) -> str:
    slug = (city or "").strip().lower()
    aliases = {c.display_name.lower(): s for s, c in cities().items()} | {"marrakesh": "marrakech",
                                                                          "casa": "casablanca"}
    slug = aliases.get(slug, slug)
    if slug not in cities():
        raise ToolInputError(f"unknown city '{city}'", "city", sorted(cities()))
    return slug


def _business(bt: str) -> str:
    slug = (bt or "").strip().lower()
    for s, b in business_types().items():
        if slug in {s, *(v.lower() for v in b.display_name.values())}:
            return s
    raise ToolInputError(f"unknown business type '{bt}'", "business_type", sorted(business_types()))


def _h3(h3_id: str) -> str:
    import h3

    if not h3.is_valid_cell(h3_id or ""):
        raise ToolInputError(f"'{h3_id}' is not a valid H3 cell id", "h3_id")
    return h3_id


def _active() -> dict:
    row = queries.active_model()
    if row is None:
        raise NotReadyError("no model has been scored yet; run the training and scoring DAGs")
    return dict(row) | {"data_date": str(row["data_date"])}


def _clean(v: Any) -> Any:
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    if isinstance(v, np.generic):
        return _clean(v.item())
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


# ----------------------------------------------------------------------------- tools
def recommend_locations(business_type: str, city: str, k: int = 10, district: str | None = None,
                        max_competitors: int | None = None, min_population: float | None = None,
                        exclude_low_confidence: bool = False, opportunity_only: bool = False) -> dict:
    """Top-k hexagons for a business type in a city, ranked by final score."""
    bt, c = _business(business_type), _city(city)
    k = max(1, min(int(k), MAX_K))
    active = _active()
    filters = {"district": district, "max_competitors": max_competitors, "min_population": min_population,
               "exclude_low_confidence": exclude_low_confidence, "opportunity_only": opportunity_only}
    df = queries.top_cells(c, bt, active["model_version"], k, **filters)
    if district and df.empty:
        raise ToolInputError(f"no scored cells match district '{district}' in {c}", "district", queries.area_names(c))
    df.insert(0, "rank", range(1, len(df) + 1))
    for col in ("final_score", "suitability", "saturation"):
        df[col] = df[col].round(3)
    df["top_reasons"] = _top_reasons(list(df["h3_id"]), bt, active["model_version"]) if len(df) else []
    return {
        "evidence": "model",
        "business_type": bt, "city": c, "filters": {k_: v for k_, v in filters.items() if v not in (None, False)},
        "results": _records(df),
        "model_version": active["model_version"], "model_family": active["family"], "data_date": active["data_date"],
        "score_definition": "final_score = calibrated suitability × (1 − λ·saturation); suitability is the "
                            "model's probability that this kind of hexagon hosts the business type",
        "caveat": "Scores rank locations by similarity to where such businesses already operate; "
                  "they are not a revenue forecast.",
    }


def _top_reasons(h3_ids: list[str], bt: str, mv: str, n: int = 3) -> list[list[str]]:
    """The n strongest positive SHAP drivers of each cell, as readable labels, so a ranked list
    can be justified without one explain_location call per result."""
    by_cell: dict[str, list[str]] = {}
    for h, feature in queries.positive_drivers(h3_ids, bt, mv):
        labels = by_cell.setdefault(h, [])
        if len(labels) < n:
            labels.append(describe(feature).description)
    return [by_cell.get(h, []) for h in h3_ids]


def explain_location(h3_id: str, business_type: str) -> dict:
    """Score, SHAP drivers, raw statistics, nearby competitors and neighbouring cells."""
    cell, bt = _h3(h3_id), _business(business_type)
    active = _active()
    mv = active["model_version"]
    catchment = get_business_type(bt).catchment_m
    score = queries.cell_score(cell, bt, mv)
    if score is None:
        raise ToolInputError(f"hexagon {cell} has no score for {bt} (not a candidate cell or outside the pilot cities)", "h3_id")
    drivers = queries.cell_drivers(cell, bt, mv)
    comps = queries.competitors_near(cell, bt, catchment)
    neigh = queries.neighbouring_scores(cell, bt, mv)
    stats = queries.cell_statistics(cell, KEY_STATS)

    drv = []
    for r in drivers.itertuples():
        info = describe(r.feature)
        drv.append({"feature": r.feature, "label": info.description, "family": info.family, "unit": info.unit,
                    "source": info.source, "value": _clean(r.value), "shap": round(float(r.shap), 4),
                    "effect": "raises" if r.shap > 0 else "lowers"})
    key_stats = []
    for name in KEY_STATS:
        if stats is not None and name in stats and stats[name] is not None:
            info = describe(name)
            key_stats.append({"feature": name, "label": info.description, "value": _clean(stats[name]),
                              "unit": info.unit, "source": info.source})
    return {
        "evidence": "model",
        "h3_id": cell, "business_type": bt, "city": score["city"], "district": score["district"],
        "neighbourhood": score["neighbourhood"], "landmark": score["landmark"],
        "centroid": {"lon": score["lon"], "lat": score["lat"]},
        "final_score": round(score["final_score"], 3), "suitability": round(score["suitability"], 3),
        "saturation": round(score["saturation"], 3), "city_rank": score["rank"], "n_cells": int(score["n_cells"]),
        "percentile": round(score["percentile"], 3), "opportunity": score["opportunity"],
        "existing_in_cell": score["n_existing"], "competitors_in_catchment": score["competitors_catchment"],
        "catchment_m": catchment, "population_in_catchment": _clean(score["pop_catchment"]),
        "low_confidence": score["low_confidence"], "confidence_reasons": list(score["confidence_reasons"]),
        "drivers": drv, "key_statistics": key_stats,
        "nearby_competitors": _records(comps), "neighbouring_cells": _records(neigh),
        "model_version": mv, "data_date": active["data_date"],
        "how_to_read_drivers": "SHAP values are contributions to the model's log-odds: positive raises the "
                               "suitability, negative lowers it, relative to an average cell.",
    }


def search_documents(query: str, city: str | None = None, doc_type: str | None = None,
                     year: int | None = None, k: int = 5) -> dict:
    """Hybrid (BM25-style full text + vector) retrieval over the document corpus."""
    from geomlab.genai.retrieval import hybrid_search

    if not query or not query.strip():
        raise ToolInputError("query must not be empty", "query")
    c = _city(city) if city else None
    hits, low = hybrid_search(query, k=max(1, min(int(k), 10)), city=c, doc_type=doc_type, year=year)
    return {
        "evidence": "document", "query": query, "low_confidence": low,
        "results": hits,
        "note": ("No sufficiently relevant passage was found; say so rather than answering from memory."
                 if low else "Cite as (document title, page)."),
    }


def query_stats(sql: str) -> dict:
    """Run a validated read-only SELECT on the analytics views."""
    try:
        safe = sql_guard.validate(sql)
    except sql_guard.SQLRejected as exc:
        raise ToolInputError(str(exc), "sql", sorted(sql_guard.ALLOWED_TABLES)) from None
    active = _active()
    df = queries.run_analytics_sql(safe)
    return {"evidence": "model", "sql": safe, "columns": list(df.columns), "rows": _records(df.head(sql_guard.MAX_ROWS)),
            "row_count": len(df), "model_version": active["model_version"], "data_date": active["data_date"]}


@lru_cache(maxsize=1)
def _champion():
    from geomlab.ml.train import load_champion

    return load_champion()


def simulate_location(h3_id: str, business_type: str, changes: dict[str, float]) -> dict:
    """Mode B (doc §7.4): live inference with the registered model on a what-if scenario —
    e.g. 'what if a tram stop opened here' → {"att_tram_stop_500m": 1}."""
    from geomlab.ml.scoring import saturation

    cell, bt = _h3(h3_id), _business(business_type)
    d = feature_dictionary()
    bad = [f for f in changes if f not in d or f.startswith("ctx")]
    if bad:
        raise ToolInputError(f"cannot change {bad}", "changes", sorted(f for f in d if not f.startswith("ctx")))
    bundle = _champion()
    base = queries.cell_features(cell)
    sc = queries.latest_competition(cell, bt)
    if base.empty:
        raise ToolInputError(f"no features for hexagon {cell}", "h3_id")
    scenario = base.copy()
    for f, v in changes.items():
        scenario[f] = float(v)
    rows = pd.DataFrame({"city": base["city"], "h3_id": [cell], "business_type": [bt]})
    out = {}
    for name, frame in (("baseline", base), ("scenario", scenario)):
        cells = bundle.cells(frame)
        pred = bundle.predict(cells, rows)
        attr = bundle.attribute(cells, rows).iloc[0].sort_values(key=np.abs, ascending=False).head(5)
        suit = float(pred["suitability"].iloc[0])
        sat = 0.0
        if sc is not None:
            sat = float(saturation(pd.Series([sc["competitors_catchment"]], dtype=float),
                                   pd.Series([sc["pop_catchment"]], dtype=float),
                                   get_business_type(bt).residents_per_business).iloc[0])
        final = suit * (1 - get_business_type(bt).saturation_lambda * sat)
        out[name] = {"suitability": round(suit, 3), "final_score": round(final, 3),
                     "top_drivers": [{"feature": f, "label": describe(f).description, "shap": round(float(v), 4)}
                                     for f, v in attr.items()]}
    return {"evidence": "model", "mode": "live_inference", "h3_id": cell, "business_type": bt, "changes": changes,
            **out, "delta_final_score": round(out["scenario"]["final_score"] - out["baseline"]["final_score"], 3),
            "model_version": bundle.model_version, "data_date": bundle.metadata.get("data_date"),
            "caveat": "Single-cell what-if: neighbouring cells and competitors are held fixed (for the GNN, "
                      "neighbour features are not re-propagated in this mode)."}


# ----------------------------------------------------------------------------- resources
def list_cities() -> list[dict]:
    return [{"slug": s, "name": c.display_name, "h3_resolution": c.h3_resolution} for s, c in cities().items()]


def map_cells(city: str, business_type: str) -> dict:
    """All scored hexagons of a city for one business type (deck.gl H3HexagonLayer input) and
    the existing businesses of that type."""
    c, bt = _city(city), _business(business_type)
    active = _active()
    rows = queries.map_scores(c, bt, active["model_version"])
    comps = queries.business_locations(c, bt)
    return {"city": c, "business_type": bt, "model_version": active["model_version"], "data_date": active["data_date"],
            "cells": [{k: (float(v) if hasattr(v, "is_finite") else v) for k, v in r.items()} for r in rows],
            "competitors": comps}


def list_pois(city: str) -> list[dict]:
    """Every point of interest of a city (existing businesses and attractors) for the map."""
    return queries.pois(_city(city))


def list_business_types() -> list[dict]:
    return [{"slug": s, "names": b.display_name, "catchment_m": b.catchment_m} for s, b in business_types().items()]


def feature_dictionary_resource() -> list[dict]:
    return [{"name": f.name, "family": f.family, "unit": f.unit, "source": f.source, "description": f.description}
            for f in feature_dictionary().values()]
