import pytest

from tsugimi.research import build, find
from tsugimi.search import snapshot


def test_isolated_research_index(tmp_path):
    data = {
        "data": [
            {
                "sources": ["https://anilist.co/anime/1"],
                "title": "Pilot",
                "tags": ["traveller"],
                "animeSeason": {"year": 2020},
                "synonyms": ["Pilot Alias"],
                "type": "TV",
            }
        ]
    }
    stats = build(tmp_path, data)
    assert stats["selected"] == 1
    assert find(tmp_path, "Pilot Alias", 1)[0]["match"] == "exact"
    assert find(tmp_path, "traveller", 1)[0]["id"] == 2
    with pytest.raises(ValueError):
        build(tmp_path, {"data": []})
    assert find(tmp_path, "traveller", 1)
    with pytest.raises(FileNotFoundError), snapshot(tmp_path):
        pass


def test_pilot_plot_search_credit_and_failed_update(tmp_path):
    import json

    from fastapi.testclient import TestClient

    from evals.retrieval.pilot import prepare
    from tsugimi.manami import import_pilot
    from tsugimi.plots import _record
    from tsugimi.web import create_app

    selection = {1: "Cowboy Bebop"}
    data = {
        "data": [
            {
                "sources": ["https://anilist.co/anime/1"],
                "title": selection[1],
                "tags": [],
                "animeSeason": {"year": 1998},
                "synonyms": [],
            }
        ]
    }
    path = tmp_path / "plots.json"
    plot = _record(
        1,
        "123",
        "A fictional orchestra discovers a forgotten moon beneath a frozen lake.",
    )
    path.write_text(json.dumps({"1": plot}))
    release = import_pilot(tmp_path, data, selection, plots=path)["release"]
    path.write_text(
        json.dumps({"1": {**plot, "description": plot["description"] + "!"}})
    )
    with pytest.raises(ValueError, match="provenance"):
        import_pilot(tmp_path, data, selection, plots=path)
    with TestClient(create_app(tmp_path)) as client:
        response = client.post("/v1/search", json={"query": "orchestra"}).json()
        assert response["hits"][0]["id"] == 2
        html = client.get(f"/works/2?release={release}").text
        assert plot["license_url"] in html and "oldid=123" in html
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        json.dumps(
            {"query": "orchestra", "qid": "q", "kind": "anime", "split": "smoke"}
        )
    )
    prepare(tmp_path, queries, tmp_path / "run", seed=1)
    card = json.loads((tmp_path / "run/pool.jsonl").read_text())
    assert plot["source_url"] in card["credit"]
