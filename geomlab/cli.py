"""Command line: every pipeline step, runnable without Airflow (the DAGs call the same functions).

  geomlab extract boundaries|osm|gee|hcp [--city C] [--force]   sources → bronze   (data/extract)
  geomlab clean grid|osm|hcp-units|names [--city C]             bronze → silver    (data/clean)
  geomlab features [--city C]        families → dbt → quality gate → gold          (data/features)
  geomlab train [--families lightgbm,mlp,gnn]                                       (ml/train)
  geomlab score                      scores → gold + PostGIS                        (ml/scoring)
  geomlab lake-init | db-init | index-docs [--force] | drift
  geomlab ask "Où ouvrir une pharmacie à Casablanca ?"
  geomlab run-all [--city C] [--skip-gee]  end-to-end local run
"""

from __future__ import annotations

import argparse
import json
import sys

from geomlab.config import cities


def _cities(arg: str | None) -> list[str]:
    return [arg] if arg else list(cities())


def cmd_extract(a) -> dict:
    from geomlab.data.extract import boundaries, gee, hcp, osm

    if a.source == "boundaries":
        return boundaries.run(_cities(a.city))
    if a.source == "osm":
        return osm.run(force_full=a.force)
    if a.source == "hcp":
        return hcp.run()
    return gee.run(_cities(a.city), force=a.force)


def cmd_clean(a) -> dict:
    from geomlab.data.clean import grid, hcp, names, osm

    if a.step == "grid":
        return {c: grid.run(c) for c in _cities(a.city)}
    if a.step == "osm":
        return osm.run(_cities(a.city))
    if a.step == "hcp-units":
        return {"version": hcp.run_units()}
    return {c: names.run(c) for c in _cities(a.city)}


def cmd_features(a) -> dict:
    from geomlab.data.features import build

    return build.run(_cities(a.city))


def cmd_train(a) -> dict:
    from geomlab.ml.train import train

    out = train(families=a.families.split(",") if a.families else None)
    return {k: v for k, v in out.items() if k != "model"}


def cmd_score(_a) -> dict:
    from geomlab.ml.scoring import run

    return run()


def cmd_lake_init(_a) -> dict:
    """Create the object-storage buckets (lake + MLflow artifacts) on RustFS/S3."""
    from geomlab.data.storage import get_lake

    lake = get_lake()
    if not lake.is_s3:
        return {"status": "local lake, nothing to create", "uri": lake.uri}
    fs, root = lake.filesystem()
    created = []
    for bucket in {root.split("/")[0], "mlflow"}:
        fs.create_dir(bucket)
        created.append(bucket)
    return {"buckets": sorted(created)}


def cmd_db_init(_a) -> dict:
    from geomlab.data.load.sql import init_schema

    init_schema()
    return {"status": "ok"}


def cmd_index_docs(a) -> dict:
    from geomlab.data.load.sql import init_schema
    from geomlab.genai.indexing import index_corpus

    init_schema()
    return index_corpus(force=a.force)


def cmd_drift(_a) -> dict:
    import pandas as pd

    from geomlab.data import storage
    from geomlab.ml.monitoring import drift_report
    from geomlab.ml.train import load_champion

    bundle = load_champion()
    ref = pd.DataFrame(bundle.metadata["training_feature_sample"])
    rep = drift_report(ref, storage.read("cell_features", columns=list(ref.columns)))
    return {"alerts": rep[rep["alert"]].to_dict("records"), "top": rep.head(10).to_dict("records")}


def cmd_ask(a) -> dict:
    from geomlab.genai.agent import ask

    return ask(a.question, provider=a.provider).to_dict()


def cmd_run_all(a) -> dict:
    """Local end-to-end run (what the Airflow DAGs do, in order)."""
    from geomlab.data.clean import grid, hcp
    from geomlab.data.clean import osm as osm_clean
    from geomlab.data.extract import boundaries, gee
    from geomlab.data.extract import hcp as hcp_extract
    from geomlab.data.extract import osm as osm_extract

    city_list = _cities(a.city)
    boundaries.run(city_list)
    for c in city_list:
        grid.run(c)
    osm_extract.run()
    osm_clean.run(city_list)
    if not a.skip_gee:
        gee.run(city_list)
    try:
        hcp_extract.run()
        hcp.run_units()
    except Exception as exc:  # noqa: BLE001 - HCP is enrichment
        print(f"HCP skipped: {exc}", file=sys.stderr)
    out = {"features": cmd_features(a), "train": cmd_train(argparse.Namespace(families=None))}
    out["score"] = cmd_score(a)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="geomlab")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract")
    s.add_argument("source", choices=["boundaries", "osm", "gee", "hcp"])
    s.add_argument("--city")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_extract)
    s = sub.add_parser("clean")
    s.add_argument("step", choices=["grid", "osm", "hcp-units", "names"])
    s.add_argument("--city")
    s.set_defaults(fn=cmd_clean)
    s = sub.add_parser("features")
    s.add_argument("--city")
    s.set_defaults(fn=cmd_features)
    s = sub.add_parser("train")
    s.add_argument("--families")
    s.set_defaults(fn=cmd_train)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    sub.add_parser("db-init").set_defaults(fn=cmd_db_init)
    sub.add_parser("lake-init").set_defaults(fn=cmd_lake_init)
    s = sub.add_parser("index-docs")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_index_docs)
    sub.add_parser("drift").set_defaults(fn=cmd_drift)
    s = sub.add_parser("ask")
    s.add_argument("question")
    s.add_argument("--provider", choices=["anthropic", "ollama"])
    s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("run-all")
    s.add_argument("--city")
    s.add_argument("--skip-gee", action="store_true")
    s.set_defaults(fn=cmd_run_all)
    a = p.parse_args(argv)
    print(json.dumps(a.fn(a), indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
