"""DuckDB warehouse where dbt builds the gold models from the silver Delta tables.

    run_dbt("build", variables)   run the dbt models + tests
    read("gold_cell_features")    read one model built by dbt
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pandas as pd

from geomlab.settings import get_settings


def _dbt_env() -> dict[str, str]:
    s = get_settings()
    env = {"LAKE_URI": s.lake_uri, "WAREHOUSE_DUCKDB": str(s.warehouse_duckdb), "DBT_PROFILES_DIR": str(s.dbt_dir)}
    if s.lake_is_s3:
        env |= {"S3_ENDPOINT_URL": s.s3_endpoint_url or "", "AWS_ACCESS_KEY_ID": s.aws_access_key_id or "",
                "AWS_SECRET_ACCESS_KEY": s.aws_secret_access_key or "", "AWS_REGION": s.aws_region}
    return env


def run_dbt(command: str = "build", variables: dict | None = None, select: str | None = None) -> None:
    """Run dbt in-process (``build`` = run models + tests); raise if anything fails."""
    from dbt.cli.main import dbtRunner

    s = get_settings()
    s.warehouse_duckdb.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(_dbt_env())
    args = [command, "--project-dir", str(s.dbt_dir), "--profiles-dir", str(s.dbt_dir),
            "--vars", json.dumps(variables or {})]
    if select:
        args += ["--select", select]
    res = dbtRunner().invoke(args)
    if not res.success:
        raise RuntimeError(f"dbt {command} failed: {res.exception or 'see dbt logs (dbt/logs)'}")


def read(model: str, path: Path | None = None) -> pd.DataFrame:
    """Read one gold model (``gold.<model>``) from the DuckDB warehouse."""
    if not model.isidentifier():
        raise ValueError(f"invalid model name {model!r}")
    path = path or get_settings().warehouse_duckdb
    with duckdb.connect(str(path)) as con:
        return con.execute(f"select * from gold.{model}").df()
