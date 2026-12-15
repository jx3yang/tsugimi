import pytest

from evals.retrieval.learn import contrasts, fit, rank, split


def test_family_holdout_applies_to_both_ends_and_ignores_ties():
    families = {1: 1, 2: 1, 3: 3, 4: 4, 5: 5, 6: 6}
    rows = [{"qid": "x", "split": "smoke", "task": "similar", "references": [1]}]
    holdout, _ = split(rows, families)
    votes = {1: {3: 5, 4: 8}, 2: {3: 7, 4: 9}, 3: {2: 6, 4: 5, 5: 2, 6: 2}}
    assert set(contrasts(votes, families, holdout)) == {(3, 4, 5), (3, 4, 6)}
    with pytest.raises(ValueError):
        split([{**rows[0], "split": "sealed"}], families)


def test_ranking_preserves_previews_and_inputs():
    hits = [{"id": i, "rank": i, "upcoming": i == 6} for i in range(1, 12)]
    ranked = rank(hits, lambda i: float(i))
    assert ranked[5]["id"] == 6 and ranked[0]["id"] == 11
    assert [h["rank"] for h in ranked] == list(range(1, 12))
    assert hits[0]["id"] == 1
    assert {h["id"] for h in ranked} == set(range(1, 12))


def test_fit_uses_preferred_minus_less_preferred():
    pytest.importorskip("numpy")
    model = fit([[1.0, -1.0], [0.5, -0.2]])
    assert model[0] > 0 > model[1]
    assert model == fit([[1.0, -1.0], [0.5, -0.2]])
    with pytest.raises(ValueError):
        fit([])


def test_supplement_skips_retrieved_franchises_and_low_support():
    from evals.retrieval.review_sample import missing

    family = {i: i for i in range(1, 9)}
    family.update({2: 1, 4: 3})
    votes = {2: 10, 3: 8, 4: 7, 5: 3, 6: 2, 7: 4, 8: 3}
    assert missing(votes, family, {1}) == {3, 5, 7}
    assert missing(votes, family, {1, 3, 7}) == {5, 8}


def test_end_to_end_only_audience_distinguishes_synthetic_candidates():
    from types import SimpleNamespace

    from evals.retrieval.learn import experiment

    np = pytest.importorskip("numpy")
    ids = range(1, 9)
    family = {i: i for i in ids}
    engine = SimpleNamespace(
        family=family,
        vectors={i: {} for i in ids},
        works={i: {"genres": [], "format": "TV", "year": 2020} for i in ids},
        prior=dict.fromkeys(ids, 0.0),
        channel=SimpleNamespace(positions=family, matrix=np.zeros((9, 2))),
        query=lambda q, kind, k: {
            "references": [int(q)],
            "strategy": "similar",
            "hits": [{"id": i, "upcoming": False} for i in range(4, 9)],
        },
    )
    cases = [
        {
            "qid": str(i),
            "query": str(i),
            "references": [i],
            "task": "similar",
            "split": "smoke",
        }
        for i in (1, 2)
    ]
    graph = {i: {j: j for j in range(4, 9)} for i in (1, 2, 3)}
    audience = SimpleNamespace(score=lambda seed, target: target / 10)
    result = experiment(engine, graph, cases, audience)
    assert result["models"]["collaborative"]["fit_seeds"] == 1
    assert result["models"]["collaborative"]["pairs"] == 10
    scores = result["observed_vote_ndcg@10"]
    assert scores["hybrid"] == scores["content"] < scores["collaborative"] == 1
    assert result["delta_vs_hybrid_ci95"]["collaborative"][0] > 0
