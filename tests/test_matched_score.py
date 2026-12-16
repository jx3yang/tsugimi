import pytest

from evals.retrieval.matched_groups import aggregate, groups
from evals.retrieval.matched_score import predictions, ranking


def test_local_slots_map_to_original_candidate_ids():
    ids = list(range(200, 300))
    rows = groups("demo")
    expected = [sorted(row, reverse=True) for row in rows]
    orders = [[row.index(i) for i in sorted(row, reverse=True)] for row in rows]
    assert ranking("demo", ids, orders) == [ids[i] for i in aggregate("demo", expected)]


@pytest.mark.parametrize(
    "bad",
    [[False, 1, 2, 3], [0, 1, 2, 2], [0, 1, 2, -1], [0, 1, 2, 4], [0, 1, 2], None],
)
def test_strict_slots(bad):
    orders = [[0, 1, 2, 3]] * 99
    with pytest.raises(ValueError):
        ranking("demo", list(range(100)), orders)
    with pytest.raises(ValueError):
        ranking("demo", list(range(100)), [*orders, bad])


def test_prediction_binding():
    orders = [[0, 1, 2, 3]] * 100
    data = {
        "inputs": "a" * 64,
        "adapter": "b" * 64,
        "model": "q35",
        "results": [{"qid": q, "released": orders, "tuned": orders} for q in "abc"],
    }
    assert predictions(data, "a" * 64, list("abc"))["b"]["released"] == orders
    for bad in (
        {"inputs": "c" * 64},
        {"adapter": "abc"},
        {"model": "unknown"},
        {"results": data["results"][:2]},
        {"results": data["results"][::-1]},
    ):
        with pytest.raises(ValueError):
            predictions({**data, **bad}, "a" * 64, list("abc"))
