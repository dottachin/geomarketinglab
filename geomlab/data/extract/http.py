"""HTTP download with retries and exponential backoff (doc §3.3 good practices)."""

from __future__ import annotations

import time
from pathlib import Path

import httpx

from geomlab.logging import get_logger
from geomlab.settings import get_settings

log = get_logger(__name__)


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": get_settings().http_user_agent},
    )


def fetch(url: str, *, retries: int = 4, timeout: float = 120.0) -> bytes:
    delay = 2.0
    for attempt in range(1, retries + 1):
        try:
            with _client(timeout) as c:
                r = c.get(url)
                r.raise_for_status()
                return r.content
        except (httpx.HTTPError, OSError) as exc:
            if attempt == retries:
                raise
            log.warning("fetch_retry url=%s attempt=%d error=%s", url, attempt, exc)
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def download_to(
    url: str, dest: Path, *, timeout: float = 1800.0, retries: int = 6
) -> Path:
    """Stream a large file (e.g. the Geofabrik PBF) to disk, resuming interrupted downloads.

    The partial file lives in ``<dest>.part``; the server validator (ETag, else
    Last-Modified) it was started against is kept in ``<dest>.part.etag``. A resume is sent
    with ``Range`` + ``If-Range`` so that, if the remote file changed in between, the server
    answers 200 with the full new file and we start over instead of splicing two versions.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    meta = dest.with_suffix(dest.suffix + ".part.etag")
    if tmp.exists() and not meta.exists():
        tmp.unlink()  # partial of unknown origin: cannot be resumed safely

    delay = 2.0
    for attempt in range(1, retries + 1):
        offset = tmp.stat().st_size if tmp.exists() else 0
        headers: dict[str, str] = {}
        if offset and meta.exists():
            headers = {"Range": f"bytes={offset}-", "If-Range": meta.read_text().strip()}
        try:
            with _client(timeout) as c, c.stream("GET", url, headers=headers) as r:
                if r.status_code == 416:  # nothing left to fetch: partial is complete
                    break
                r.raise_for_status()
                resuming = r.status_code == 206
                if not resuming:
                    validator = r.headers.get("etag") or r.headers.get("last-modified")
                    if validator:
                        meta.write_text(validator)
                    else:
                        meta.unlink(missing_ok=True)
                elif offset:
                    log.info("download_resume url=%s offset=%d", url, offset)
                with tmp.open("ab" if resuming else "wb") as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        fh.write(chunk)
            break
        except (httpx.HTTPError, OSError) as exc:
            if attempt == retries:
                raise
            log.warning("download_retry url=%s attempt=%d error=%s", url, attempt, exc)
            time.sleep(delay)
            delay *= 2

    tmp.replace(dest)
    meta.unlink(missing_ok=True)
    return dest
