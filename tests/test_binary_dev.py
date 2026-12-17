from types import SimpleNamespace

import pytest

from training.binary_dev import measure, select


def test_binary_selection_excludes_both_sides_and_deduplicates():
    families = {1: 1, 2: 1, 3: 3, 4: 4, 5: 5, 6: 5}
    works = {i: {"description": "text"} for i in families}
    edges = {2: {4, 5}, 1: {2, 3, 5, 6}, 3: {5}, 4: {3}}
    assert select(families, works, edges, {3}, {3}) == {1: {5}}
    works[1]["description"] = " "
    assert select(families, works, edges, {3}, {3}) == {2: {4, 5}}


def test_binary_counts_pool_misses_and_keeps_unretrieved_targets():
    family = {i: i for i in range(102)}
    ids = list(range(100))
    assert measure(ids, {100}, family) == (0, 0, 0)
    dcg, r10, r100 = measure(ids, {0, 50, 101}, family)
    assert 0 < dcg < 1
    assert (r10, r100) == pytest.approx((1 / 3, 2 / 3))
    with pytest.raises(ValueError):
        measure([0, 0], {0}, family)


def test_tuned_routing_has_one_result_list(monkeypatch):
    import sys

    from training import experiment

    fake = SimpleNamespace(predict=lambda engine, rows: [[0.1, 0.8]])
    monkeypatch.setitem(sys.modules, "training.tuned", fake)
    import training

    monkeypatch.setattr(training, "tuned", fake, raising=False)
    monkeypatch.setattr(
        experiment,
        "prepare",
        lambda *args: {"ids": [2, 3], "qid": "0", "seed": 1, "query": "A"},
    )
    engine = SimpleNamespace(
        works={i: {"title": str(i)} for i in range(1, 4)}, upcoming=set()
    )
    (row,) = experiment.run(engine, ["A"], 2, False, method="tuned")
    assert row["ranked_ids"] == {"tuned": [3, 2]}
    assert row["tuned"] == ["3", "2"]
