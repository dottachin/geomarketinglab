"""Features build: clean silver → per-cell feature families → dbt gold → quality gate → publish.

    build_city(city)   satellite + census cleaning, feature families and cell names for one city
    run(cities)        build_city for each city, then dbt, the quality gate and publishing

A new published version of ``gold.cell_features`` / ``gold.training_set`` is a new training
dataset version (Delta time travel, logged to MLflow by training).
"""

from __future__ import annotations

from geomlab.config import cities, model_config
from geomlab.data import storage
from geomlab.data.clean import gee, hcp, names
from geomlab.data.features import dictionary, families, quality
from geomlab.data.load import warehouse
from geomlab.logging import get_logger

log = get_logger(__name__)

# dbt model in the warehouse → published gold table
GOLD_MODELS = {"gold_cell_features": "cell_features", "gold_training_set": "training_set"}


def build_city(city_slug: str) -> None:
    """Everything after the grid and OSM cleaning for one city."""
    gee.run(city_slug)
    hcp.run_cells(city_slug)
    families.run(city_slug)
    try:
        names.run(city_slug)
    except Exception as exc:  # noqa: BLE001 - UI labels only: must not block the feature build
        log.error("cell_names_failed city=%s error=%s", city_slug, exc)


def dbt_variables() -> dict:
    c = model_config()["candidates"]
    rings, feats = dictionary.context_spec()
    return {"min_population": c["min_population"], "min_attractors_1km": c["min_attractors_1km"],
            "min_builtup_ratio": c["min_builtup_ratio"], "context_rings": rings, "context_features": feats}


def publish() -> dict[str, int]:
    """Copy the dbt-built gold models to the lake; return the new table versions."""
    versions = {name: storage.write(name, warehouse.read(model), description=f"dbt model {model}")
                for model, name in GOLD_MODELS.items()}
    log.info("gold_published versions=%s", versions)
    return versions


def run(city_slugs: list[str] | None = None) -> dict:
    for city in city_slugs or list(cities()):
        build_city(city)
    warehouse.run_dbt("build", dbt_variables())
    report = quality.run(warehouse.read("gold_cell_features"))
    if not report.ok:
        raise SystemExit(f"data-quality gate failed: {report.errors}")
    return {"gold_versions": publish(), "warnings": report.warnings}
