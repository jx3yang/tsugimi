import json

import pytest

from tsugimi.manami import import_pilot
from tsugimi.search import search, snapshot


def release():
    return {
        "data": [
            {
                "sources": ["https://anilist.co/anime/1"],
                "title": "Cowboy Bebop",
                "animeSeason": {"year": 1998},
                "type": "TV",
                "episodes": 26,
                "tags": ["bounty hunter"],
                "synonyms": ["Bebop"],
            }
        ]
    }


def test_pilot_source_isolation(tmp_path):
    report = import_pilot(tmp_path, release(), {1: "Cowboy Bebop"})
    assert report["selected"] == 1
    assert search(tmp_path, "Harbor")["hits"] == []
    assert search(tmp_path, "Bebop")["hits"][0]["match"] == "exact"
    assert search(tmp_path, "bounty")["hits"][0]["year"] == 1998
    with snapshot(tmp_path) as (_, db):
        work = json.loads(db.execute("select body from works").fetchone()[0])
        assert "Manami" in work["source"]
        assert work["source_url"] == "https://anilist.co/anime/1"
        assert not work["description"]
        assert work["tags"] == ["bounty hunter"]
        assert work["genres"] == []
    changed = release()
    changed["data"][0]["title"] = "Impostor"
    with pytest.raises(ValueError):
        import_pilot(tmp_path, changed, {1: "Cowboy Bebop"})
    assert search(tmp_path, "Bebop")["release"] == report["release"]


def test_reject_duplicates_and_unknowns(tmp_path):
    data = release()
    data["data"] *= 2
    with pytest.raises(ValueError):
        import_pilot(tmp_path, data, {1: "Cowboy Bebop"})
    with pytest.raises(ValueError):
        import_pilot(tmp_path, release(), {20: "Naruto"})
    assert not (tmp_path / "current").exists()


def test_pilot_web_and_guard(tmp_path):
    from fastapi.testclient import TestClient

    from tsugimi.catalog import refresh
    from tsugimi.ingest import demo
    from tsugimi.web import create_app

    report = import_pilot(tmp_path, release(), {1: "Cowboy Bebop"})
    with pytest.raises(ValueError):
        refresh(tmp_path, demo(), "fixture")
    client = TestClient(create_app(tmp_path))
    html = client.post("/", data={"query": "bounty"}).text
    assert "Cowboy Bebop" in html and "Manami" in html and "SYNTHETIC" not in html
    detail = client.get(f"/works/2?release={report['release']}").text
    assert "https://anilist.co/anime/1" in detail and "Dataset license" in detail


def test_archive_digest(tmp_path):
    from tsugimi.manami import read_archive

    file = tmp_path / "data.zst"
    file.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="checksum"):
        read_archive(file)


def test_lookup_cli(monkeypatch, capsys):
    from tsugimi import cli
    from tsugimi.ingest import Record

    monkeypatch.setattr("sys.argv", ["tsugimi", "lookup", "1"])
    monkeypatch.setattr(
        cli,
        "lookup",
        lambda kind, key: Record(id=key, type=kind.upper(), title={"english": "Test"}),
    )
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["work"]["id"] == 1
