"""Extract: HCP census tables (RGPH 2024, doc §3.1), with checksum monitoring.

There is no public API: files are downloaded from the URLs in ``config/hcp.yaml`` and stored
in bronze only when their SHA-256 changed. Manual upload is supported too: drop a file into
``data/manual/hcp/<filename>`` and the next run uses it instead of downloading (useful if
the HCP site blocks bots).

    run()       download and store what changed; returns {file: status}
    latest()    newest stored copy of each file, {config name: bytes}
"""

from __future__ import annotations

import hashlib

from geomlab.config import hcp_config
from geomlab.data import storage
from geomlab.data.extract.http import fetch
from geomlab.logging import get_logger
from geomlab.settings import get_settings

log = get_logger(__name__)
SOURCE = "hcp"


def fetch_file(spec: dict) -> bytes:
    manual = get_settings().data_dir / "manual" / "hcp" / spec["filename"]
    return manual.read_bytes() if manual.exists() else fetch(spec["url"])


def run() -> dict[str, str]:
    status: dict[str, str] = {}
    for name, spec in hcp_config()["files"].items():
        fname = spec["filename"]
        try:
            data = fetch_file(spec)
        except Exception as exc:  # one failing file must not block the others
            log.error("hcp_download_failed file=%s error=%s", fname, exc)
            status[name] = "failed"
            continue
        digest = hashlib.sha256(data).hexdigest()
        if storage.last_token(SOURCE, fname) == digest:
            status[name] = "unchanged"
            continue
        storage.save_raw(SOURCE, fname, data, url=spec["url"], change_token=digest)
        status[name] = "changed"
    log.info("hcp_extract status=%s", status)
    if all(v == "failed" for v in status.values()):
        raise RuntimeError("every HCP download failed")
    return status


def latest() -> dict[str, bytes]:
    out = {}
    for name, spec in hcp_config()["files"].items():
        data = storage.latest_raw(SOURCE, spec["filename"])
        if data is not None:
            out[name] = data
    return out
