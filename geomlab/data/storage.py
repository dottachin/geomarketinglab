"""The lake: where every stage of the data pipeline reads and writes (doc §4.2).

    <LAKE_URI>/bronze/<source>/ingest_date=YYYY-MM-DD/<file>   raw downloads, never overwritten
    <LAKE_URI>/bronze/_manifest                                 one row per raw file (Delta)
    <LAKE_URI>/silver/<table>                                   cleaned tables, EPSG:4326 (Delta)
    <LAKE_URI>/gold/<table>                                     model features, labels, scores (Delta)

Raw files (bronze), used by ``data.extract`` and ``data.clean``::

    save_raw(source, filename, payload, change_token=...)   store a download
    latest_raw(source, filename)                            bytes of the newest copy, or None
    last_token(source, filename)                            change token of the newest copy

Tables (silver/gold), used by everything after extraction::

    read("grid", city)                 one city's rows (GeoDataFrame for geometry tables)
    write("poi", df, city)             replace that city's rows only
    write("scores", df)                replace the whole table

Geometries are stored as WKB (Delta has no geometry type) and read back in EPSG:4326.
Delta versions double as training-data versions (doc §6.4, logged to MLflow).
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError
from shapely import from_wkb, to_wkb

from geomlab.geo import WGS84
from geomlab.logging import get_logger
from geomlab.settings import get_settings

log = get_logger(__name__)
LAYERS = ("bronze", "silver", "gold")
MANIFEST = "_manifest"


# ============================================================================= tables catalog
@dataclass(frozen=True)
class Table:
    layer: str
    geo: bool = False      # has a geometry column; read back as a GeoDataFrame
    by_city: bool = True   # has a ``city`` column; per-city writes replace only that city


TABLES: dict[str, Table] = {
    # clean/grid.py
    "city_boundary": Table("silver", geo=True),
    "admin_units": Table("silver", geo=True),
    "grid": Table("silver", geo=True),
    "h3_neighbors": Table("silver"),
    # clean/osm.py
    "poi": Table("silver"),
    "places": Table("silver"),
    "roads": Table("silver", geo=True),
    "road_nodes": Table("silver"),
    "landuse": Table("silver", geo=True),
    "buildings": Table("silver"),
    # clean/gee.py, clean/hcp.py, clean/names.py
    "gee_cells": Table("silver"),
    "hcp_units": Table("silver", by_city=False),
    "hcp_cells": Table("silver"),
    "cell_names": Table("silver"),
    # features/families.py
    "cell_demand": Table("silver"),
    "cell_economic": Table("silver"),
    "cell_attractors": Table("silver"),
    "cell_accessibility": Table("silver"),
    "cell_environment": Table("silver"),
    "cell_competition": Table("silver"),
    # features/build.py (gold) and ml/scoring.py
    "cell_features": Table("gold"),
    "training_set": Table("gold"),
    "scores": Table("gold"),
    "shap_drivers": Table("gold", by_city=False),
}


# ============================================================================= Delta lake
class Lake:
    def __init__(self, uri: str | None = None, storage_options: dict[str, str] | None = None):
        s = get_settings()
        self.uri = (uri or s.lake_uri).rstrip("/")
        self.storage_options = storage_options if storage_options is not None else s.storage_options()
        self.is_s3 = self.uri.startswith("s3://")
        if not self.is_s3:
            Path(self.uri).mkdir(parents=True, exist_ok=True)

    def table_uri(self, layer: str, name: str) -> str:
        if layer not in LAYERS:
            raise ValueError(f"unknown layer {layer!r}")
        return f"{self.uri}/{layer}/{name}"

    def write(self, layer: str, name: str, df: pd.DataFrame, *, mode: str = "overwrite",
              predicate: str | None = None, description: str | None = None) -> int:
        """Write a (Geo)DataFrame as a Delta table and return the new version. ``predicate``
        with ``mode="overwrite"`` replaces only the matching rows (one city)."""
        if predicate is not None and not self.exists(layer, name):
            predicate = None  # the first write creates the table
        write_deltalake(
            self.table_uri(layer, name), _to_arrow(df), mode=mode, predicate=predicate,
            schema_mode="overwrite" if (mode == "overwrite" and predicate is None) else "merge",
            storage_options=self.storage_options, description=description,
        )
        version = self.version(layer, name)
        log.info("delta_write table=%s/%s rows=%d version=%s", layer, name, len(df), version)
        return version

    def read(self, layer: str, name: str, *, version: int | None = None,
             columns: list[str] | None = None, filters: list[tuple] | None = None) -> pd.DataFrame:
        dt = DeltaTable(self.table_uri(layer, name), version=version, storage_options=self.storage_options)
        return dt.to_pyarrow_table(columns=columns, filters=filters).to_pandas()

    def read_geo(self, layer: str, name: str, **kw) -> gpd.GeoDataFrame:
        df = self.read(layer, name, **kw)
        return gpd.GeoDataFrame(df, geometry=from_wkb(df.pop("geometry").to_numpy()), crs=WGS84)

    def exists(self, layer: str, name: str) -> bool:
        try:
            DeltaTable(self.table_uri(layer, name), storage_options=self.storage_options)
            return True
        except TableNotFoundError:
            return False

    def version(self, layer: str, name: str) -> int:
        return DeltaTable(self.table_uri(layer, name), storage_options=self.storage_options).version()

    @lru_cache(maxsize=1)  # noqa: B019 - one filesystem per Lake instance
    def filesystem(self) -> tuple[pafs.FileSystem, str]:
        """(pyarrow filesystem, root path) for the raw files."""
        if not self.is_s3:
            return pafs.LocalFileSystem(), self.uri
        o = self.storage_options
        endpoint = o.get("AWS_ENDPOINT_URL")
        fs = pafs.S3FileSystem(
            access_key=o.get("AWS_ACCESS_KEY_ID"), secret_key=o.get("AWS_SECRET_ACCESS_KEY"),
            region=o.get("AWS_REGION", "us-east-1"),
            endpoint_override=endpoint.split("://", 1)[-1] if endpoint else None,
            scheme="http" if (endpoint or "").startswith("http://") else "https",
            allow_bucket_creation=True,
        )
        return fs, self.uri.removeprefix("s3://")


def _to_arrow(df: pd.DataFrame) -> pa.Table:
    if isinstance(df, gpd.GeoDataFrame):
        gdf = df.to_crs(WGS84) if df.crs is not None else df
        plain = pd.DataFrame(gdf.drop(columns=[gdf.geometry.name]))
        plain["geometry"] = to_wkb(gdf.geometry.to_numpy())
        df = plain
    return pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)


@lru_cache(maxsize=1)
def get_lake() -> Lake:
    return Lake()


# ============================================================================= tables
def _table(name: str) -> Table:
    if name not in TABLES:
        raise KeyError(f"unknown table {name!r}; known: {sorted(TABLES)}")
    return TABLES[name]


def exists(name: str, lake: Lake | None = None) -> bool:
    return (lake or get_lake()).exists(_table(name).layer, name)


def version(name: str, lake: Lake | None = None) -> int:
    return (lake or get_lake()).version(_table(name).layer, name)


def read(name: str, city: str | list[str] | None = None, *, columns: list[str] | None = None,
         version: int | None = None, geo: bool | None = None, missing_ok: bool = False,
         lake: Lake | None = None) -> pd.DataFrame | gpd.GeoDataFrame:
    """Read a table, optionally one city or a list of cities. ``geo`` overrides the catalog;
    ``missing_ok`` returns an empty frame when the table does not exist yet."""
    t, lake = _table(name), lake or get_lake()
    if missing_ok and not lake.exists(t.layer, name):
        return pd.DataFrame(columns=columns or [])
    filters = None
    if city is not None:
        filters = [("city", "in", list(city))] if isinstance(city, list) else [("city", "=", city)]
    reader = lake.read_geo if (t.geo if geo is None else geo) else lake.read
    return reader(t.layer, name, columns=columns, version=version, filters=filters)


def write(name: str, df: pd.DataFrame, city: str | None = None, *, description: str | None = None,
          lake: Lake | None = None) -> int:
    """Write a table and return its new version: one city's rows, or the whole table."""
    t, lake = _table(name), lake or get_lake()
    if city is None:
        return lake.write(t.layer, name, df, description=description)
    if not t.by_city:
        raise ValueError(f"table {name!r} is not partitioned by city")
    return lake.write(t.layer, name, df.assign(city=city), predicate=f"city = '{city}'", description=description)


# ============================================================================= raw files (bronze)
@dataclass(frozen=True)
class RawFile:
    source: str
    object_key: str
    url: str | None
    sha256: str
    size_bytes: int
    change_token: str
    ingest_date: str
    ingested_at: str


RAW_COLUMNS = list(RawFile.__dataclass_fields__)


def raw_files(source: str | None = None, lake: Lake | None = None) -> pd.DataFrame:
    """Manifest rows (all sources, or one), oldest first."""
    lake = lake or get_lake()
    if not lake.exists("bronze", MANIFEST):
        return pd.DataFrame(columns=RAW_COLUMNS)
    df = lake.read("bronze", MANIFEST)
    if source is not None:
        df = df[df["source"] == source]
    return df.sort_values("ingested_at")


def _named(m: pd.DataFrame, filename: str) -> pd.DataFrame:
    return m[m["object_key"].str.rsplit("/", n=1).str[-1] == filename]


def get_raw(object_key: str, lake: Lake | None = None) -> bytes:
    fs, root = (lake or get_lake()).filesystem()
    with fs.open_input_stream(f"{root}/{object_key}") as fh:
        return fh.read()


def latest_raw(source: str, filename: str, lake: Lake | None = None) -> bytes | None:
    """Bytes of the newest stored copy of ``filename``, or None if never stored."""
    rows = _named(raw_files(source, lake), filename)
    return None if rows.empty else get_raw(rows.iloc[-1]["object_key"], lake)


def last_token(source: str, filename: str | None = None, lake: Lake | None = None) -> str | None:
    """Change token of the newest raw file of ``source`` (optionally one file name)."""
    rows = raw_files(source, lake)
    if filename is not None:
        rows = _named(rows, filename)
    return None if rows.empty else str(rows.iloc[-1]["change_token"])


def save_raw(source: str, filename: str, payload: bytes | Path, *, url: str | None = None,
             change_token: str | None = None, ingest_day: date | None = None,
             lake: Lake | None = None) -> RawFile:
    """Store a download under ``bronze/<source>/ingest_date=<day>/`` and record it in the
    manifest. Bronze is immutable: a file already stored that day is never overwritten."""
    lake = lake or get_lake()
    data = payload.read_bytes() if isinstance(payload, Path) else payload
    day = (ingest_day or date.today()).isoformat()
    key = f"bronze/{source}/ingest_date={day}/{filename}"
    fs, root = lake.filesystem()
    path = f"{root}/{key}"
    fs.create_dir(path.rsplit("/", 1)[0], recursive=True)
    if _file_exists(fs, path):
        existing = raw_files(source, lake)
        existing = existing[existing["object_key"] == key]
        if not existing.empty:
            log.info("bronze_exists key=%s (immutable, skipping write)", key)
            return RawFile(**{k: existing.iloc[-1][k] for k in RAW_COLUMNS})
    with fs.open_output_stream(path) as out:
        out.write(data)
    entry = RawFile(source=source, object_key=key, url=url, sha256=hashlib.sha256(data).hexdigest(),
                    size_bytes=len(data), change_token=change_token or hashlib.sha256(data).hexdigest(),
                    ingest_date=day, ingested_at=datetime.now(UTC).isoformat())
    lake.write("bronze", MANIFEST, pd.DataFrame([asdict(entry)]), mode="append")
    return entry


def _file_exists(fs: pafs.FileSystem, path: str) -> bool:
    try:
        return fs.get_file_info(path).type != pafs.FileType.NotFound
    except FileNotFoundError:  # some S3 backends raise instead of reporting NotFound
        return False


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def from_parquet_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(data))
