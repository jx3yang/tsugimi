from math import log2

import pytest

from evals.retrieval.ceiling import metrics, summarize


def test_family_recall_and_oracle_have_global_denominator():
    family = {1: 1, 2: 1, 3: 3, 4: 4, 5: 5}
    scores = metrics([5, 2, 3], {1: 3, 2: 7, 3: 3, 4: 15}, family)
    assert scores["recall@10"] == pytest.approx(2 / 3)
    assert scores["oracle@10"] == pytest.approx(
        (3 + 2 / log2(3)) / (4 + 3 / log2(3) + 2 / log2(4))
    )
    assert scores["ndcg@10"] < scores["oracle@10"]


def test_support_split_uses_seeds_and_rejects_incomparable_pools():
    family = {i: i for i in range(1, 7)}
    votes = {"a": (1, {3: 3}), "b": (2, {4: 5})}
    rows = [
        {"qid": qid, "rankings": {"hybrid": [3, 5], "other": [5, 3]}} for qid in votes
    ]
    report = summarize(rows, votes, family, {1})
    assert report["all"]["hybrid"]["recall@100"] == 0.5
    assert report["supported"]["other"]["oracle@10"] == 1
    assert report["unsupported"]["hybrid"]["oracle@10"] == 0
    rows[0]["rankings"]["other"] = [3, 6]
    with pytest.raises(ValueError):
        summarize(rows, votes, family, {1})


def test_cutoffs_and_disabled_duplicate_families():
    family = {i: i for i in range(1, 103)}
    result = metrics(list(range(1, 102)), {10: 3, 50: 4, 100: 5, 101: 6, 1: 2}, family)
    assert [result[f"recall@{k}"] for k in (10, 50, 100)] == [0.25, 0.5, 0.75]
    with pytest.raises(ValueError):
        metrics([1, 1], {1: 3}, family)
