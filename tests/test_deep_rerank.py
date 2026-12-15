import pytest

from evals.retrieval.deep_rerank import evaluate, rerank


def test_rerank_all_candidates_before_cutoff():
    ids = list(range(100))
    scores = [0.0] * 99 + [1.0]
    ranked, blend = rerank(ids, scores)
    assert ranked == [99, *ids[:-1]]
    assert blend[:10] == ids[:10]
    assert sorted(blend) == ids
    rows = [{"seed": 100, "ids": ids}]
    # One relevant title inside the pool and another beyond rank 100.
    results = evaluate(
        rows,
        {"student": [ranked], "hybrid": [ids]},
        {100: {99: 4, 101: 3}},
        {i: i for i in range(102)},
    )
    assert results["hybrid"]["recall@10"] == 0
    assert results["student"]["recall@10"] == 0.5
    assert results["student"]["ndcg@10"] > results["hybrid"]["ndcg@10"]
    assert results["student"]["entrants"] == 1
    assert results["student"]["added_total"] == 1
    assert results["student"]["lost_total"] == 0
    assert results["student"]["recall@100"] == results["hybrid"]["recall@100"] == 0.5


@pytest.mark.parametrize(
    "scores", [[1] * 99, [1] * 101, [1] * 99 + [float("nan")], [float("inf")] * 100]
)
def test_invalid_scores(scores):
    with pytest.raises(ValueError, match="finite"):
        rerank(list(range(100)), scores)


def test_repeat_or_change_candidate():
    ids = list(range(100))
    with pytest.raises(ValueError, match="unique"):
        rerank(ids[:-1] + [0], [0] * 100)
    with pytest.raises(ValueError, match="Candidate set"):
        evaluate([{"ids": ids}], {"hybrid": [ids[:-1] + [101]]}, {}, {})
