import httpx

from geomlab.data.extract import http

BODY = b"0123456789" * 1000
ETAG = '"v1"'


def _transport(body: bytes, etag: str, fail_after: int | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        if rng and request.headers.get("if-range") == etag:
            start = int(rng.split("=")[1].rstrip("-"))
            return httpx.Response(206, content=body[start:], headers={"etag": etag})
        content = body if fail_after is None else body[:fail_after]
        return httpx.Response(200, content=content, headers={"etag": etag})

    return httpx.MockTransport(handler)


def _patch(monkeypatch, transport):
    monkeypatch.setattr(http, "_client", lambda timeout: httpx.Client(transport=transport))


def test_fresh_download(tmp_path, monkeypatch):
    _patch(monkeypatch, _transport(BODY, ETAG))
    dest = http.download_to("https://x/f.pbf", tmp_path / "f.pbf")
    assert dest.read_bytes() == BODY
    assert not (tmp_path / "f.pbf.part").exists()
    assert not (tmp_path / "f.pbf.part.etag").exists()


def test_resume_same_version(tmp_path, monkeypatch):
    (tmp_path / "f.pbf.part").write_bytes(BODY[:4000])
    (tmp_path / "f.pbf.part.etag").write_text(ETAG)
    _patch(monkeypatch, _transport(BODY, ETAG))
    assert http.download_to("https://x/f.pbf", tmp_path / "f.pbf").read_bytes() == BODY


def test_restart_when_remote_changed(tmp_path, monkeypatch):
    (tmp_path / "f.pbf.part").write_bytes(b"stale" * 100)
    (tmp_path / "f.pbf.part.etag").write_text('"old"')
    new = b"N" * 3000
    _patch(monkeypatch, _transport(new, ETAG))
    assert http.download_to("https://x/f.pbf", tmp_path / "f.pbf").read_bytes() == new


def test_partial_without_validator_is_discarded(tmp_path, monkeypatch):
    (tmp_path / "f.pbf.part").write_bytes(b"junk")
    _patch(monkeypatch, _transport(BODY, ETAG))
    assert http.download_to("https://x/f.pbf", tmp_path / "f.pbf").read_bytes() == BODY
