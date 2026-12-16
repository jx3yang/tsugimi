from types import SimpleNamespace

import pytest

from training.expanded_replay import check_scores, compare


def test_plot_missingness_and_alignment():
    row = {"ids": list(range(100))}
    e = SimpleNamespace(
        works={i: {"description": "story" if i else " "} for i in row["ids"]}
    )
    scores = [None] + [0.1] * 99
    check_scores(e, row, scores)
    for invalid in [
        scores[1:],
        scores[::-1],
        [0.2] * 100,
        scores[:-1] + [None],
        scores[:-1] + [float("nan")],
        scores[:-1] + [2.0],
    ]:
        with pytest.raises(ValueError):
            check_scores(e, row, invalid)


def test_compare_keeps_out_of_pool_labels_in_denominator():
    ids = list(range(100))
    base = {"ids": ids, "logits": ids}
    better = {"ids": ids[:-1] + [100], "logits": ids}
    rows = [
        {"seed": 101, "baseline": base, "expanded": better},
        {"seed": 102, "baseline": base, "expanded": base},
    ]
    votes = {101: {100: 3, 103: 3}, 102: {99: 4}}
    family = {i: i for i in range(104)}
    report = compare(rows, votes, family)
    assert report == compare(rows[::-1], votes, family)
    assert report["metrics"]["recall@10"]["expanded"] == 0.75
    assert report["metrics"]["recall@100"]["baseline"] == 0.5
    assert report["metrics"]["ndcg@10"]["expanded"] > 0.5
    assert report["distinct_top10"] == {"baseline": 10, "expanded": 11}
