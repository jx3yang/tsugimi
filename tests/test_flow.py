import json
import subprocess

import pytest
from fastapi.testclient import TestClient

from tsugimi.catalog import publish, sync
from tsugimi.ingest import demo
from tsugimi.search import search
from tsugimi.web import create_app


def test_restart(tmp_path):
    pages = demo()
    sync(tmp_path, pages[0])
    with pytest.raises(ValueError):
        publish(tmp_path)
    broken = dict(pages[1], errors=["incomplete"])
    with pytest.raises(ValueError):
        sync(tmp_path, broken)
    with pytest.raises(ValueError):
        sync(tmp_path, pages[2])
    for page in pages:
        sync(tmp_path, page)
    version = publish(tmp_path)
    result = search(tmp_path, "glass harbor", "manga")
    assert result["hits"][0]["year"] == 2019
    assert len(result["hits"]) == 1
    sync(tmp_path, pages[0])
    assert search(tmp_path, "Glass Harbor")["release"] == version
    assert publish(tmp_path) == version


def test_clients(tmp_path):
    def cli(*args):
        return json.loads(
            subprocess.check_output(["tsugimi", "--root", str(tmp_path), *args])
        )

    client = TestClient(create_app(tmp_path))
    assert client.get("/ready").status_code == 503
    cli("demo")
    assert client.get("/ready").status_code == 200
    data = cli("search", "GLASS  harbor", "--kind", "anime")
    assert len(data["hits"]) == 1
    assert data["hits"][0]["match"] == "exact"
    assert (
        client.post(
            "/v1/search", json={"query": "GLASS  harbor", "kind": "anime"}
        ).json()
        == data
    )
    response = client.post("/", data={"query": "Glass Harbor", "kind": "anime"})
    assert "Glass Harbor" in response.text and "2019" not in response.text
    hit = data["hits"][0]
    link = f"/works/{hit['id']}?release={data['release']}"
    assert link in response.text
    assert "lighthouse" in client.get(link).text
    assert client.post("/v1/search", json={"query": " "}).status_code == 422
    assert client.get("/works/1?release=old").status_code == 410
    assert cli("search", "lighthouse")["hits"][0]["id"] == hit["id"]
    assert cli("search", "Harbor of Glass")["hits"][0]["match"] == "exact"
    assert cli("search", "Hidden")["hits"] == []
    assert cli("search", '"**')["hits"] == []
    assert cli("search", "Paper Moon")["hits"][0]["year"] is None


def test_failed_refresh_and_corruption(tmp_path, monkeypatch):
    import os

    pages = demo()
    for page in pages:
        sync(tmp_path, page)
    version = publish(tmp_path)
    changed = demo()[0]
    changed["data"]["Page"]["media"][0]["seasonYear"] = 2026
    with pytest.raises(ValueError, match="changed"):
        sync(tmp_path, changed)
    replace = os.replace

    def fail_pointer(src, dst):
        if dst.name == "current":
            raise OSError("simulated interrupted promotion")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_pointer)
    with pytest.raises(OSError):
        publish(tmp_path)
    assert search(tmp_path, "Harbor")["release"] == version
    (tmp_path / f"{version}.db").write_bytes(b"broken")
    with pytest.raises(OSError, match="checksum"):
        search(tmp_path, "Harbor")


def test_page_rollback(tmp_path):
    import sqlite3

    first, second, last = demo()
    sync(tmp_path, first)
    second["data"]["Page"]["media"].append(first["data"]["Page"]["media"][0])
    with pytest.raises(sqlite3.IntegrityError):
        sync(tmp_path, second)
    sync(tmp_path, demo()[1])
    sync(tmp_path, last)
    publish(tmp_path)
    assert len(search(tmp_path, "Harbor")["hits"]) == 2


def test_markup_and_filters(tmp_path):
    first, *rest = demo()
    first["data"]["Page"]["media"][0]["description"] = "<script>bad()</script>"
    for page in [first, *rest]:
        sync(tmp_path, page)
    v = publish(tmp_path)
    client = TestClient(create_app(tmp_path))
    assert "&lt;script&gt;" in client.get(f"/works/2?release={v}").text
    assert client.get("/v1/works/999").status_code == 404
    assert search(tmp_path, 'Harbor " OR *', kind="manga", k=1)["hits"][0]["id"] == 3
    assert (
        search(tmp_path, "Harbor of Glass", kind="manga")["hits"][0]["match"]
        == "lexical"
    )
