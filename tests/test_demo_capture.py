"""Public demo freshness and CLI/HTTP/browser parity without the research runtime."""

import json

import pytest

from scripts import demo_capture as demo


def test_published_demo_matches_ranking_sources():
    manifest = json.loads(demo.MANIFEST.read_text())
    assert manifest["source_sha256"] == demo.fingerprint(), (
        "Ranking or studio changed. Recapture and verify both queries with scripts/demo_capture.py."
    )
    assert manifest["gif_sha256"] == demo.digest(demo.GIF)
    assert manifest["method"] == demo.METHOD and manifest["k"] == demo.K
    assert len(bytes.fromhex(manifest["model_sha256"])) == 32
    assert tuple(row["query"] for row in manifest["queries"]) == demo.QUERIES
    for row in manifest["queries"]:
        assert len(set(row["ranked_ids"])) == len(row["ranked_ids"]) == demo.K
        assert len(row["titles"]) == demo.K and all(row["titles"])
        assert row["candidates"] == 100


@pytest.mark.parametrize(
    "fault", ["query", "method", "id", "title", "position", "extra"]
)
def test_capture_refuses_mismatched_results(fault):
    query = "Anime like Lighthouse"
    request = {"query": query, "method": demo.METHOD, "k": demo.K}
    meta = {"query": query, "candidates": 100, "reference": "Lighthouse"}
    cards = [
        {"id": i, "title": f"Sea {i}", "upcoming": False} for i in range(1, demo.K + 1)
    ]
    rendered = [[c["id"], c["title"], f"{c['id']:02d}"] for c in cards]
    cli = {
        **meta,
        "ranked_ids": {demo.METHOD: [c["id"] for c in cards]},
        demo.METHOD: [c["title"] for c in cards],
    }
    api = {**meta, "results": {demo.METHOD: cards}}
    assert demo.verify(query, cli, request, api, rendered)["query"] == query
    if fault == "query":
        request["query"] = "Anime like Sunset"
    elif fault == "method":
        request["method"] = "compare"
    elif fault == "id":
        cards[0]["id"] = 123
    elif fault == "title":
        rendered[0][1] = "Sunset"
    elif fault == "position":
        rendered[0][2] = "03"
    else:
        api["results"]["hybrid"] = cards
    with pytest.raises(ValueError):
        demo.verify(query, cli, request, api, rendered)
