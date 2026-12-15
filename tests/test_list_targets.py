import pytest

from evals.retrieval.list_targets import targets
from training.list_groups import combine, groups


def test_teacher_disagreement_survives_export():
    ids = list(range(10, 18))
    row = {
        "ids": ids,
        "pairs": [[a, b] for a in ids for b in ids if a < b and (a, b) != (10, 11)],
    }
    order = [ids, ids[::-1]]
    assert targets(row, order, ["ABCDEFGH", "GHFEDCBA"]) == [
        list(range(8)),
        [1, 0, 2, 3, 4, 5, 6, 7],
    ]
    with pytest.raises(ValueError, match="disagree"):
        targets(row, order, ["ABCDEFGH", "HGFEDCBA"])
    with pytest.raises(ValueError, match="permutation"):
        targets(row, order, ["ABCDEFGH", "AGFEDCBA"])


def test_groups_cover_every_slot_and_remove_position_bias():
    windows = groups("demo")
    assert windows == groups("demo") and windows != groups("other")
    assert all(len(set(row)) == 8 for row in windows)
    assert all(
        sorted(column) == list(range(100)) for column in zip(*windows, strict=True)
    )
    logits = [[j * 10 + slot for slot in range(8)] for j in range(100)]
    assert combine("demo", logits) == [0.0] * 100
    for row, vec in zip(windows, logits, strict=True):
        if 99 in row:
            vec[row.index(99)] += 1
    scores = combine("demo", logits)
    assert scores.index(max(scores)) == 99
    with pytest.raises(ValueError):
        combine("demo", logits[:-1])
    logits[1][3] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        combine("demo", logits)
