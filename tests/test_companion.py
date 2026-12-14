from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from scripts import fetch_companion as companion


def test_coverage(tmp_path, monkeypatch):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as f:
        for kind in ("anime", "manga"):
            f.writestr(
                f"{kind}_dataset.csv",
                "mal_id,title,genres,synopsis\n"
                f"1,Example,Comedy,{'x' * 60}\n"
                f"2,Repeated,,{'x' * 60}\n"
                "2,Repeated,,\n"
                f"3,Unknown,,No synopsis has been added {'x' * 60}\n",
            )
    monkeypatch.setattr(companion, "SHA256", sha256(archive.read_bytes()).hexdigest())
    results = companion.report(archive)
    assert results["anime"] == results["manga"]
    assert results["anime"]["unique_ids"] == 3
    assert results["anime"]["repeated_ids"] == 1
    assert results["anime"]["candidate_ids"] == 1
    assert results["anime"]["nonempty"]["synopsis"] == 3


def test_invalid_archive_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(companion, "urlopen", lambda *args, **kwargs: BytesIO(b"bad"))
    path = tmp_path / "absent.zip"
    with pytest.raises(ValueError, match="checksum"):
        companion.fetch(path)
    assert list(tmp_path.iterdir()) == []
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        companion.report(path)
