import pytest

from evals.retrieval.metrics import score


def test_known_grades():
    grades = {1: 1, 2: 2, 3: 0}
    assert score([1, 2, 3], grades)["ndcg@10"] == pytest.approx(0.79670758)
    assert score([2, 1], grades)["ndcg@10"] == 1
    assert score([3, 1], grades)["recall@100"] == 0.5
    assert score([3, 1], grades)["mrr@10"] == 0.5
    assert score([], grades)["ndcg@10"] == 0


@pytest.mark.parametrize(
    "ids,grades", [([1, 1], {1: 1}), ([2], {1: 2}), ([], {1: 0}), ([1], {1: 3})]
)
def test_invalid(ids, grades):
    with pytest.raises(ValueError):
        score(ids, grades)


def test_demo_scores(tmp_path):
    from evals.retrieval.smoke import run

    assert run(tmp_path)["metrics"] == {
        "hit@1": 1,
        "mrr@10": 1,
        "ndcg@10": 1,
        "recall@100": 1,
    }
