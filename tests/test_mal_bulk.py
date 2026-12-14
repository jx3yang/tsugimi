import io
from dataclasses import replace
from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts import fetch_mal_bulk as bulk

SAMPLE = bulk.RELEASES["2026"]


def make_response(raw, extra=False):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        z.writestr(SAMPLE.filename, raw)
        if extra:
            z.writestr("unexpected.csv", "unexpected")
    buffer.seek(0)
    return buffer


def test_fetch_once(tmp_path, monkeypatch):
    raw = b"anime_id,Synopsis\n1,Test synopsis\n"
    release = replace(SAMPLE, digest=sha256(raw).hexdigest(), size=len(raw))
    requests = []

    def get(url, timeout):
        requests.append(url)
        return make_response(raw)

    monkeypatch.setattr(bulk, "urlopen", get)
    path = tmp_path / "data" / SAMPLE.filename
    bulk.fetch(path, release)
    bulk.fetch(path, release)
    assert path.read_bytes() == raw
    assert requests == [SAMPLE.url]
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        bulk.fetch(path, release)
    assert requests == [SAMPLE.url]


@pytest.mark.parametrize("extra", [False, True])
def test_invalid_download_leaves_no_file(tmp_path, monkeypatch, extra):
    raw = b"wrong"
    release = replace(SAMPLE, size=len(raw))
    monkeypatch.setattr(bulk, "urlopen", lambda *a, **kw: make_response(raw, extra))
    with pytest.raises(ValueError, match="member" if extra else "checksum"):
        bulk.fetch(tmp_path / SAMPLE.filename, release)
    assert not list(tmp_path.iterdir())


def test_counts_exclude_placeholders(tmp_path):
    path = tmp_path / SAMPLE.filename
    path.write_text(
        'Synopsis,Rating\n"Example, part 1",G\nNo description available for this anime.,UNKNOWN\nNo synopsis has been added for this series yet.,\n,PG\n'
    )
    assert bulk.summarize(path) == {
        "rows": 4,
        "nonplaceholder_synopses": 1,
        "ratings": 2,
    }
