import sqlite3

from tsugimi.catalog import write_index
from tsugimi.recommend import Ranker


def catalog(tmp_path):
    def item(i, title, genres):
        return {
            "id": i,
            "kind": "anime",
            "title": title,
            "aliases": [title.lower()],
            "genres": genres,
            "year": 2010,
            "source": "fixture",
            "description": "",
        }

    works = [
        item(2, "Moon Hunters", ["Adventure", "Shounen"]),
        item(4, "Moon Hunters Season 2", ["Adventure", "Shounen"]),
        item(6, "Red City", ["Adventure", "Shounen"]),
        item(8, "Blue World", ["Adventure", "Romance"]),
        item(10, "Other Planet", ["Mystery"]),
    ]
    works[0]["metadata"] = {"relatedAnime": ["https://anilist.co/anime/2"]}
    path = tmp_path / "catalog.db"
    write_index(path, works)
    return Ranker(sqlite3.connect(path))


def test_similar_excludes_references_and_franchises(tmp_path):
    engine = catalog(tmp_path)
    hits = engine.retrieve("anime like Moon Hunters", "anime", 10)
    assert hits == [6, 8]
    assert engine.retrieve("anime like Moon Hunters and Red City", "anime", 10) == [8]
    assert engine.retrieve("anime like Unknown Series", "all", 10) == []
    assert engine.retrieve("anime like Moon Hunters", "manga", 10) == []
    assert engine.retrieve("Moon Hunters", "anime", 1) == [2]


def test_discover_filters_before_truncation(tmp_path):
    engine = catalog(tmp_path)
    assert set(engine.retrieve("shonen adventure anime", "anime", 10)) == {2, 6}
    assert set(engine.retrieve("adventure anime without romance", "anime", 10)) == {
        2,
        6,
    }


def test_api_and_html_follow_same_decision(tmp_path):
    from fastapi.testclient import TestClient

    from tsugimi.catalog import refresh
    from tsugimi.ingest import demo
    from tsugimi.web import create_app

    pages = demo()
    for page in pages:
        for row in page["data"]["Page"]["media"]:
            row["genres"] = ["Adventure"]
    refresh(tmp_path, pages, "initial")
    with TestClient(create_app(tmp_path)) as client:
        data = {"kind": "anime", "query": "anime like Glass Harbor"}
        result = client.post("/v1/search", json=data).json()
        assert result["strategy"] == "similar" and result["references"] == [2]
        assert [h["title"] for h in result["hits"]] == ["Night Train"]
        html = client.post("/", data=data).text
        assert "Shared traits · adventure" in html and ">Glass Harbor<" not in html


def test_benchmark_detects_wrong_expected_reference(tmp_path):
    from evals.retrieval.benchmark import evaluate

    engine = catalog(tmp_path)
    case = {
        "task": "similar",
        "kind": "anime",
        "qid": "s1",
        "split": "smoke",
        "query": "anime like Moon Hunters",
        "references": [6],
        "include": [],
        "exclude": [],
    }
    failures = evaluate(engine, [case])["failure_examples"]
    assert failures == {
        "parse_error": ["s1"],
        "self_match": ["s1"],
        "franchise_leak": ["s1"],
    }


def test_upcoming_is_capped_labeled_and_never_forced(tmp_path):
    works = []
    for i in range(1, 14):
        works.append(
            {
                "id": i * 2,
                "kind": "anime",
                "title": f"Series {i}",
                "aliases": [f"series {i}"],
                "genres": ["Adventure"],
                "description": "",
                "year": 2026,
                "source": "demo",
                "metadata": {
                    "status": "UPCOMING" if i <= 3 else "FINISHED",
                    "score": {"arithmeticMean": 10 if i <= 3 else 8},
                },
            }
        )
    path = tmp_path / "future.db"
    write_index(path, works)
    engine = Ranker(sqlite3.connect(path))
    result = engine.query("adventure anime", "anime", 10)
    assert [h["rank"] for h in result["hits"] if h.get("upcoming")] == [6]
    assert engine.retrieve("adventure anime", "anime", 3) == [8, 10, 12]
    assert engine.retrieve("Series 1", "anime", 1) == [2]
    assert engine.query("Series 1", "anime", 1)["hits"][0]["upcoming"]
    assert 2 not in engine.retrieve("anime like Series 1", "anime", 10)
    for i in engine.upcoming:
        engine.prior[i] = 0.001
    assert not engine.upcoming.intersection(
        engine.retrieve("adventure anime", "anime", 10)
    )


def test_accept_either_genre_without_relaxing_other_constraints(tmp_path):
    engine = catalog(tmp_path)
    assert set(engine.retrieve("romance or mystery anime", "anime", 10)) == {8, 10}
    assert set(
        engine.retrieve("romance or mystery anime without adventure", "anime", 10)
    ) == {10}
    assert set(engine.retrieve("romance and mystery anime", "anime", 10)) == set()
