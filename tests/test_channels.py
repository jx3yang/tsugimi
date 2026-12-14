import sqlite3

import pytest

from tsugimi.catalog import write_index
from tsugimi.channels import SemanticChannel
from tsugimi.recommend import Ranker


class Encoder:
    def encode_queries(self, texts):
        return [[0.0, 1.0] for _ in texts]


def sample(tmp_path):
    np = pytest.importorskip("numpy")
    path = tmp_path / "sample.db"
    works = [
        {
            "id": 2 * i,
            "title": name,
            "kind": "anime",
            "aliases": [name.lower()],
            "genres": genres,
            "description": "",
            "source": "demo",
            "year": 2000,
        }
        for i, (name, genres) in enumerate(
            [
                ("North Wind", ["Adventure"]),
                ("North Wind Season 2", ["Adventure"]),
                ("Moon Light", ["Drama"]),
                ("Forest Spirit", ["Adventure"]),
                ("Sunrise", ["Adventure", "Romance"]),
            ],
            start=1,
        )
    ]
    write_index(path, works)
    matrix = np.array(
        [[1, 0], [1, 0], [0.96, 0.28], [0.8, 0.6], [1, 0]], dtype=np.float32
    )
    channel = SemanticChannel(np.arange(2, 11, 2), matrix, Encoder(), {})
    return sqlite3.connect(path), channel


def test_dense_finds_plot_neighbors_and_keeps_constraints(tmp_path):
    db, channel = sample(tmp_path)
    r = Ranker(db, method="dense", channel=channel)
    assert r.retrieve("anime like North Wind without romance", "anime", 2) == [6, 8]
    assert r.retrieve(
        "anime like North Wind with adventure without romance", "anime", 10
    ) == [8]
    assert r.retrieve("North Wind", "anime", 1) == [2]
    assert r.retrieve("anime like a missing show", "anime", 10) == []
    assert r.retrieve("a journey into the forest", "anime", 1) == [8]


def test_hybrid_separates_soft_expansion_and_hard_filters(tmp_path):
    db, channel = sample(tmp_path)
    channel.themes = {2: ("romance",)}
    r = Ranker(db, method="hybrid", channel=channel)
    result = r.query("anime like North Wind without romance", "anime", 10)
    assert result["exclude"] == ["romance"]
    assert not {2, 4, 10}.intersection(h["id"] for h in result["hits"])
    assert result["expansion"] == []
    assert r.query("anime like North Wind", "anime", 1)["expansion"] == ["romance"]
    assert r.retrieve("North Wind", "anime", 1) == [2]
    assert r.retrieve("anime like North Wind", "manga", 10) == []


def test_rerank_validates_scores_and_protects_previews():
    from tsugimi.intent import Intent
    from tsugimi.rerank import rerank

    class Scorer:
        def score(self, query, documents):
            return list(range(len(documents)))

    class Broken:
        def score(self, query, documents):
            return [float("nan")] * len(documents)

    works = {i: {"description": "story", "genres": []} for i in range(11)}
    hits = [{"id": i, "rank": i, "upcoming": i == 6} for i in range(1, 11)]
    result = {"hits": hits.copy(), "expansion": []}
    intent = Intent("similar", (0,))
    rerank(Broken(), works, result, intent, "anime like pilot")
    assert result["reranker"] == "fallback" and result["hits"] == hits
    rerank(Scorer(), works, result, intent, "anime like pilot")
    assert result["reranker"] == "cross"
    assert [r["rank"] for r in result["hits"]] == list(range(1, 11))
    assert result["hits"][5] == hits[5]
    assert {h["id"] for h in result["hits"]} == set(range(1, 11))


def test_plot_points_to_series_but_preserves_sequel_match(tmp_path):
    db, channel = sample(tmp_path)
    db.execute("update works set body=json_set(body,'$.format','TV') where id in (2,4)")
    channel.matrix[0] = [1, 0]
    channel.matrix[1] = [0, 1]
    r = Ranker(db, method="dense", channel=channel)
    hit = r.query("a tale of two travelers", "anime", 1)["hits"][0]
    assert hit["id"] == 2 and hit["matched_work_id"] == 4
    assert r.retrieve("North Wind Season 2", "anime", 1) == [4]
    assert r.retrieve("the second season about travelers", "anime", 1) == [4]


def test_capture_isolates_expansion_and_keeps_reference_out(tmp_path):
    from evals.retrieval.capture import compare
    from evals.retrieval.targets import summarize

    db, channel = sample(tmp_path)
    channel.themes = {2: ("adventure",)}
    ranker = Ranker(db, method="hybrid", channel=channel)
    rankings = compare(ranker, "anime like North Wind")
    assert set(rankings) == {"bm25", "metadata", "dense", "hybrid", "expanded"}
    assert 2 in rankings["bm25"]
    for method, ids in rankings.items():
        if method != "bm25":
            assert not {2, 4}.intersection(ids)
    assert channel.themes == {2: ("adventure",)}
    assert summarize([1, 11, None])["ndcg@10"] == pytest.approx(1 / 3)


def test_english_word_variants_respect_medium(tmp_path):
    from tsugimi.lexical import StemmedPlots

    db, _ = sample(tmp_path)
    db.execute(
        "update works set body=json_set(body,'$.description','Cooking a meal') where id=2"
    )
    db.execute(
        "update works set kind='manga',body=json_set(body,'$.description','A cook') where id=4"
    )
    db.commit()
    plots = StemmedPlots(db)
    assert plots.retrieve("cook", "anime", 100) == [2]
    assert plots.retrieve("cook", "manga", 100) == [4]
    assert plots.retrieve("!!!", "anime", 100) == []
