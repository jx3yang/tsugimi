import pytest

from evals.retrieval.pretrained import compare


def test_order_alignment_and_average():
    ids = list(range(100))
    rows = [{"qid": "q", "ids": ids}]
    orders, stability = compare(
        rows, {"forward": {"q": ids}, "reverse": {"q": ids[::-1]}}
    )
    assert orders["forward"][0] == ids[::-1]
    assert orders["reverse"][0] == ids
    assert orders["rank_mean"][0] == ids
    assert stability == {"same_winner": 0, "mean_shared_top10": 0}
    with pytest.raises(ValueError, match="Unmatched"):
        compare(rows, {"point": {"other": ids}})


def test_reverse_scores_are_in_original_candidate_order():
    scores = {"q": list(range(100))}
    orders, stability = compare(
        [{"qid": "q", "ids": list(range(100, 200))}],
        {"forward": scores, "reverse": scores},
    )
    assert orders["rank_mean"][0][0] == 199
    assert stability == {"same_winner": 1, "mean_shared_top10": 10}


def test_historical_sensitivity_uses_first_known_franchise_year():
    from types import SimpleNamespace

    from evals.retrieval.pretrained import historical

    engine = SimpleNamespace(
        family={**{i: i for i in range(12)}, 12: 0},
        works={0: {"year": 2026}, 1: {"year": 2025}, 12: {"year": 2019}},
    )
    result = historical(
        [{"seed": 11}], {"hybrid": [list(range(11))]}, {11: {0: 3, 10: 5}}, engine
    )["hybrid"]
    assert result["post_2022_top10"] == 1
    assert result["recall@10"] == 1.0


def test_hybrid_controls_separate_rating_and_entry_adjustments():
    from evals.retrieval.hybrid_controls import controls

    ids = [1, 2, 3]
    meta = {1: 0.1, 2: 0.0, 3: 0.0}
    dense = {1: 0.0, 2: 0.0, 3: 0.0}
    prior = {1: -0.09, 2: 0.1, 3: 0.0}
    rating = {1: 0.0, 2: 0.1, 3: 0.0}
    ranks = controls(ids, meta, dense, prior, rating)
    assert ranks["no_rating"] == [2, 3, 1]
    assert ranks["no_entry"] == [2, 1, 3]
    assert ranks["no_prior"] == [1, 2, 3]
