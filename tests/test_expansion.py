from types import SimpleNamespace

import pytest

from evals.retrieval.colikes import CoLikes
from evals.retrieval.expansion import expand, replay


def engine():
    works = {
        i: {"kind": "anime", "metadata": {"status": "FINISHED"}} for i in range(140)
    }
    family = {i: i for i in works}
    family.update({101: 0, 102: 1, 104: 103})
    works[105]["metadata"]["status"] = "UPCOMING"
    works[106]["kind"] = "manga"
    return SimpleNamespace(works=works, family=family)


class Evidence:
    def __init__(self, scores):
        self.scores = scores

    def score(self, seed, item):
        return self.scores.get((seed, item), 0.0)


def test_slot_budget_and_cold_start():
    e = engine()
    ids = tuple(range(1, 101))
    assert expand(e, Evidence({}), 0, ids) == ids
    graph = Evidence({(0, i): 1 for i in range(101, 140)})
    assert expand(e, graph, 0, ids) == (*ids[:80], 103, *range(107, 126))


def test_alignment_uses_local_ids_and_strongest_new_family():
    np = pytest.importorskip("numpy")
    ids = tuple(range(1, 101))
    index = CoLikes(
        [0, 103, 104], [20, 20, 20], np.array([[0, 10, 20], [10, 0, 0], [20, 0, 0]])
    )
    assert expand(engine(), index, 0, ids) == (*ids[:99], 104)


def test_replay_fails_on_changed_order_or_reference():
    e = engine()
    ids = list(range(1, 101))
    e.query = lambda q, k, n: {
        "strategy": "similar",
        "references": [0],
        "unresolved": [],
        "include": [],
        "exclude": [],
        "hits": [{"id": i} for i in ids],
    }
    assert replay(e, "example", 0, ids) == tuple(ids)
    for seed, expected in [(0, ids[::-1]), (3, ids)]:
        with pytest.raises(ValueError):
            replay(e, "example", seed, expected)
    e.family[1] = 0
    with pytest.raises(ValueError):
        replay(e, "example", 0, ids)


def test_recall_changes_in_both_directions_with_fixed_top_ten():
    from evals.retrieval.expansion import evaluate

    ids = tuple(range(1, 101))
    new = (*ids[:-1], 107)
    pools = ((0, ids, new), (108, ids, new), (109, ids, ids))
    votes = {0: {107: 4}, 108: {100: 4}, 109: {7: 4}}
    report = evaluate(pools, votes, engine().family)
    assert report["changed_queries"] == 2
    assert report["new_slots"] == 2
    delta = report["metrics"]["recall@100"]["delta"]
    assert delta["wins"] == delta["losses"] == 1
    assert report["metrics"]["recall@10"]["delta"]["mean"] == 0
    assert report["metrics"]["ndcg@10"]["delta"]["mean"] == 0
