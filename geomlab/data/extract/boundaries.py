"""Extract: city boundaries and administrative units from OpenStreetMap (Nominatim geocoding +
Overpass via OSMnx, doc §3.1), stored raw in bronze as GeoJSON.

Boundaries change rarely, so the change token is the content hash: an unchanged download
is not stored again.

    run(cities)          download and store; returns {city: "changed" | "unchanged"}
    latest(city, kind)   newest stored boundary ("boundary") or admin units ("admin")
"""

from __future__ import annotations

import hashlib
import io

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from geomlab.config import City, cities
from geomlab.data import storage
from geomlab.geo import WGS84
from geomlab.logging import get_logger
from geomlab.settings import get_settings

log = get_logger(__name__)
SOURCE = "boundaries"


def _osmnx():
    import osmnx as ox

    ox.settings.cache_folder = str(get_settings().data_dir / "cache" / "osmnx")  # not the cwd
    return ox


def fetch_boundary(city: City) -> gpd.GeoDataFrame:
    if city.bbox:
        s, w, n, e = city.bbox
        return gpd.GeoDataFrame({"city": [city.slug]}, geometry=[box(w, s, e, n)], crs=WGS84)
    gdf = _osmnx().geocode_to_gdf(city.osm_query)[["geometry"]].dissolve().reset_index(drop=True)
    gdf["city"] = city.slug
    return gdf.to_crs(WGS84)


def fetch_admin_units(boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    admin = _osmnx().features_from_polygon(boundary.geometry.iloc[0], tags={"boundary": "administrative"})
    admin = admin[admin.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index()
    keep = [c for c in ("name", "name:fr", "admin_level", "ref") if c in admin.columns]
    admin = admin[keep + ["geometry"]].copy()
    admin["admin_level"] = pd.to_numeric(admin.get("admin_level"), errors="coerce")
    return admin.to_crs(WGS84)


def _filename(city_slug: str, kind: str) -> str:
    return f"{city_slug}_{kind}.geojson"


def run(city_slugs: list[str] | None = None) -> dict[str, str]:
    status = {}
    for slug in city_slugs or list(cities()):
        boundary = fetch_boundary(cities()[slug])
        changed = False
        for kind, gdf in (("boundary", boundary), ("admin", fetch_admin_units(boundary))):
            payload = gdf.to_json().encode()
            token = hashlib.sha256(payload).hexdigest()
            if storage.last_token(SOURCE, _filename(slug, kind)) != token:
                storage.save_raw(SOURCE, _filename(slug, kind), payload, change_token=token)
                changed = True
        status[slug] = "changed" if changed else "unchanged"
        log.info("boundaries city=%s status=%s", slug, status[slug])
    return status


def latest(city_slug: str, kind: str) -> gpd.GeoDataFrame:
    data = storage.latest_raw(SOURCE, _filename(city_slug, kind))
    if data is None:
        raise FileNotFoundError(f"no bronze {kind} for {city_slug}; run the boundaries extraction")
    return gpd.read_file(io.BytesIO(data)).set_crs(WGS84, allow_override=True)
