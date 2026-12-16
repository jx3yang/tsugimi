from collections import Counter
from itertools import permutations

import pytest

from evals.retrieval.matched_groups import aggregate, groups


@pytest.mark.parametrize("schedule", [0, 1])
def test_balanced_connected_schedule(schedule):
    rows = groups("test", schedule)
    assert rows == groups("test", schedule)
    assert rows != groups("another", schedule)
    assert rows != groups("test", 1 - schedule)
    assert len({frozenset(row) for row in rows}) == len(rows) == 100
    assert all(len(row) == len(set(row)) == 4 for row in rows)
    assert all(sorted(slot) == list(range(100)) for slot in zip(*rows, strict=True))
    # Slots A and B alone cover a spanning cycle.
    assert [row[1] for row in rows] == [row[0] for row in rows[1:] + rows[:1]]
    assert len({pair for row in rows for pair in permutations(row, 2)}) == 1200


def test_balanced_votes_break_ties_independently_of_slot_and_schedule():
    tied = aggregate("test", groups("test"))
    assert sorted(tied) == list(range(100))
    assert tied != list(range(100))
    assert tied != [row[0] for row in groups("test")]
    assert tied == aggregate("test", groups("test", 1), 1)
    assert tied != aggregate("another", groups("another"))


def test_borda_averages_over_all_four_appearances():
    rows = groups("test")
    orders = [sorted(row, key=lambda i: i * 37 % 100) for row in rows]
    rank_sum: Counter[int] = Counter()
    for order in orders:
        for rank, i in enumerate(order):
            rank_sum[i] += rank
    result = aggregate("test", orders)
    assert rank_sum[result[0]] == rank_sum[0] == 0
    assert rank_sum[result[-1]] == rank_sum[27] == 12  # 27 * 37 mod 100 = 99
    assert [rank_sum[i] for i in result] == sorted(rank_sum.values())


@pytest.mark.parametrize(
    "bad",
    [
        "short",
        "extra",
        "swap",
        "repeat",
        "foreign",
        "bool",
        "float",
        "missing",
        "schedule",
    ],
)
def test_reject_malformed_orders(bad):
    orders = [list(row) for row in groups("test")]
    row = next(row for row in orders if 1 in row)
    if bad == "short":
        orders.pop()
    elif bad == "extra":
        orders.append(row)
    elif bad == "swap":
        orders[0], orders[1] = orders[1], orders[0]
    elif bad == "repeat":
        row.append(1)
    elif bad == "foreign":
        row[0] = 100
    elif bad == "bool":
        row[row.index(1)] = True
    elif bad == "float":
        row[row.index(1)] = 1.0  # type: ignore[call-overload]
    elif bad == "missing":
        row.pop()
    with pytest.raises(ValueError):
        aggregate("test", orders, int(bad == "schedule"))


@pytest.mark.parametrize(
    "qid,schedule", [("", 0), ("test", -1), ("test", True), ("test", 2)]
)
def test_reject_invalid_keys(qid, schedule):
    with pytest.raises(ValueError):
        groups(qid, schedule)
