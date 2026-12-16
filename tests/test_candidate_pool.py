from types import SimpleNamespace

import pytest

from training import candidate_pool, experiment
from tsugimi.intent import Intent


def catalog():
    return SimpleNamespace(
        aliases={"moon": {1}},
        works={
            i: {
                "metadata": {"status": "FINISHED"},
                "kind": "anime",
                "title": str(i),
                "description": "Sky",
            }
            for i in range(1, 150)
        },
        family={i: i for i in range(1, 150)},
        upcoming=set(),
        query=lambda *args: {"hits": [{"id": i} for i in range(2, 102)]},
    )


def test_audience_deduplicates_and_preserves_all_hybrid_results(monkeypatch):
    e = catalog()
    e.family[102] = 1
    e.family[103] = 2
    e.family[105] = 104
    monkeypatch.setattr(candidate_pool, "neighbors", lambda m: {1: range(1, 149)})
    r = experiment.prepare(e, "Moon", 0, "shrunk")
    assert r["ids"] == [*range(2, 102), 104, *range(106, 125)]
    e.works[106]["metadata"]["status"] = "UPCOMING"
    with pytest.raises(ValueError, match="Ineligible"):
        experiment.prepare(e, "Moon", 0, "penalized")


def test_unknown_viewer_support_preserves_baseline(monkeypatch):
    e = catalog()
    monkeypatch.setattr(candidate_pool, "neighbors", lambda m: {})
    got = experiment.prepare(e, "Moon", 0, "shrunk")
    assert got.pop("base_size") == 100
    assert got == experiment.prepare(e, "Moon", 0)


@pytest.mark.parametrize(
    "query", ["anime like Moon without horror", "action anime", "chill afternoons"]
)
def test_filters_and_discovery_cannot_be_bypassed(query):
    with pytest.raises(ValueError, match="unfiltered"):
        experiment.prepare(catalog(), query, 0, "shrunk")


def test_hybrid120_never_silently_reorders_prefix():
    e = catalog()
    e._rank = lambda *args: [{"id": i} for i in range(2, 122)]
    assert experiment.prepare(e, "Moon", 0, "hybrid120")["ids"] == list(range(2, 122))
    with pytest.raises(ValueError, match="prefix"):
        candidate_pool.extend(e, Intent("similar", (1,)), "Moon", [100], "hybrid120")


def test_precompute_masks_small_pairs_and_orders_ties():
    np = pytest.importorskip("numpy")
    sparse = pytest.importorskip("scipy.sparse")
    from evals.retrieval.audience_index import build

    x = sparse.csr_matrix(
        np.array([[1, 1, 0, 0]] * 10 + [[1, 0, 1, 0]] * 10 + [[1, 0, 0, 1]] * 9)
    )
    tables = build(catalog(), x, [4, 3, 2, 1], batch=2)
    assert set(tables) == {"shrunk", "penalized"}
    for table in tables.values():
        assert table[0, :3].tolist() == [2, 3, 0]
        assert not table[3].any()


def test_compare_rescores_the_base_list_separately(monkeypatch):
    e = catalog()
    monkeypatch.setattr(candidate_pool, "neighbors", lambda m: {1: range(102, 122)})

    def live(engine, rows):
        assert [len(r["ids"]) for r in rows] == [120, 100]
        return {r["qid"]: r["ids"] for r in rows}

    monkeypatch.setattr(experiment, "live", live)
    monkeypatch.setattr(
        experiment,
        "predict",
        lambda engine, rows, plots: [plots[r["qid"]] for r in rows],
    )
    (result,) = experiment.run(e, ["Moon"], 2, True, pool="shrunk")
    assert result["added"] == 20
    assert result["ranked_ids"] == {
        "hybrid": [2, 3],
        "jina-mlp-base": [101, 100],
        "jina-mlp": [121, 120],
    }


def test_bad_index_with_correct_metadata_rejected(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    path = tmp_path / "stale.npz"
    np.savez(
        path,
        ids=np.array([1]),
        shrunk=np.zeros((1, 120), dtype=np.int64),
        catalog=candidate_pool.CATALOG,
        recipe=candidate_pool.RECIPE,
    )
    monkeypatch.setattr(candidate_pool, "INDEX", path)
    candidate_pool.neighbors.cache_clear()
    with pytest.raises(ValueError, match="invalid"):
        candidate_pool.neighbors("shrunk")
