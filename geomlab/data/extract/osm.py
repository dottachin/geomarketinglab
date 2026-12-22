"""Extract: OpenStreetMap, Geofabrik Morocco extract + daily replication diffs (doc §3.1).

Change detection uses the replication sequence number in Geofabrik's ``state.txt``:

* no base extract yet, or it is older than ``FULL_REFRESH_DAYS`` → download the full
  ``morocco-latest.osm.pbf`` into bronze;
* otherwise, if the remote sequence number is ahead of ours → download only the missing
  ``.osc.gz`` diffs into bronze and apply them to the local working copy with pyosmium;
* if the sequence number did not move → nothing to do.

The working copy (``data/cache/osm/morocco.osm.pbf``) is a cache that can always be rebuilt
from bronze (full extract + later diffs), so bronze stays the source of truth.

    run(force_full)          download what changed
    ensure_working_copy()    path of the local PBF, rebuilt from bronze if missing
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from geomlab.data import storage
from geomlab.data.extract.http import download_to, fetch
from geomlab.logging import get_logger
from geomlab.settings import get_settings

log = get_logger(__name__)
SOURCE = "osm"
EXTRACT_NAME = "morocco-latest.osm.pbf"
FULL_REFRESH_DAYS = 7  # doc §3.1: "Daily diffs available; full extract weekly"


@dataclass(frozen=True)
class ReplicationState:
    sequence: int
    timestamp: str


def parse_state(text: str) -> ReplicationState:
    seq = re.search(r"sequenceNumber=(\d+)", text)
    ts = re.search(r"timestamp=(\S+)", text)
    if not seq:
        raise ValueError("state.txt has no sequenceNumber")
    return ReplicationState(int(seq.group(1)), (ts.group(1).replace("\\:", ":") if ts else ""))


def diff_url(base: str, seq: int) -> str:
    """Replication diff URL: sequence 4321 → ``000/004/321.osc.gz``."""
    s = f"{seq:09d}"
    return f"{base.rstrip('/')}/{s[0:3]}/{s[3:6]}/{s[6:9]}.osc.gz"


def working_copy() -> Path:
    return get_settings().data_dir / "cache" / "osm" / "morocco.osm.pbf"


def _stored(suffix: str) -> pd.DataFrame:
    m = storage.raw_files(SOURCE)
    return m[m["object_key"].str.endswith(suffix)]


def _pbf_sequence(path: Path) -> int | None:
    import osmium

    header = osmium.io.Reader(str(path), osmium.osm.osm_entity_bits.NOTHING).header()
    value = header.get("osmosis_replication_sequence_number", "")
    return int(value) if value.isdigit() else None


def _apply_diffs(pbf: Path, diffs: list[Path]) -> None:
    """Merge .osc.gz change files into the working PBF (pyosmium MergeInputReader)."""
    import osmium

    reader = osmium.MergeInputReader()
    for d in diffs:
        reader.add_file(str(d))
    tmp = pbf.with_suffix(".new.pbf")
    tmp.unlink(missing_ok=True)
    writer = osmium.SimpleWriter(str(tmp))
    try:
        reader.apply_to_reader(osmium.io.Reader(str(pbf)), writer, with_history=False)
    finally:
        writer.close()
    tmp.replace(pbf)


def run(force_full: bool = False) -> dict:
    s = get_settings()
    remote = parse_state(fetch(s.osm_state_url).decode())
    token = storage.last_token(SOURCE)
    local_seq = int(token) if token else None
    fulls = _stored(".osm.pbf")
    last_full = None if fulls.empty else date.fromisoformat(fulls.iloc[-1]["ingest_date"])
    wc = working_copy()

    if (force_full or local_seq is None or last_full is None or not wc.exists()
            or (date.today() - last_full) > timedelta(days=FULL_REFRESH_DAYS)):
        log.info("osm_full_download url=%s seq=%d", s.osm_pbf_url, remote.sequence)
        download_to(s.osm_pbf_url, wc)
        # ask the extract itself which sequence it corresponds to (header), fall back to remote
        seq = _pbf_sequence(wc) or remote.sequence
        storage.save_raw(SOURCE, EXTRACT_NAME, wc, url=s.osm_pbf_url, change_token=str(seq))
        return {"status": "full", "sequence": seq}

    if remote.sequence <= local_seq:
        log.info("osm_unchanged seq=%d", local_seq)
        return {"status": "unchanged", "sequence": local_seq}

    base = s.osm_state_url.rsplit("/", 1)[0]
    diffs: list[Path] = []
    for seq in range(local_seq + 1, remote.sequence + 1):
        url = diff_url(base, seq)
        data = fetch(url)
        name = f"diff-{seq:09d}.osc.gz"
        storage.save_raw(SOURCE, name, data, url=url, change_token=str(seq))
        p = wc.parent / name
        p.write_bytes(data)
        diffs.append(p)
    _apply_diffs(wc, diffs)
    for p in diffs:
        p.unlink(missing_ok=True)
    log.info("osm_diffs_applied from=%d to=%d", local_seq + 1, remote.sequence)
    return {"status": "diffs", "sequence": remote.sequence, "n_diffs": len(diffs)}


def ensure_working_copy() -> Path:
    wc = working_copy()
    if wc.exists():
        return wc
    fulls = _stored(".osm.pbf")
    if fulls.empty:
        raise FileNotFoundError("no OSM extract in bronze; run the OSM extraction first")
    full = fulls.iloc[-1]
    wc.parent.mkdir(parents=True, exist_ok=True)
    wc.write_bytes(storage.get_raw(full["object_key"]))
    m = storage.raw_files(SOURCE)
    later = m[(m["ingested_at"] > full["ingested_at"]) & m["object_key"].str.contains("/diff-")]
    paths = []
    for key in later["object_key"]:
        p = wc.parent / key.rsplit("/", 1)[-1]
        p.write_bytes(storage.get_raw(key))
        paths.append(p)
    if paths:
        _apply_diffs(wc, paths)
    log.info("osm_working_copy_rebuilt diffs=%d at=%s", len(paths), datetime.now(UTC).isoformat())
    return wc
