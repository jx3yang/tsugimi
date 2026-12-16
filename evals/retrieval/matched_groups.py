"""Balanced four-way comparisons over a frozen list of 100 candidates."""

from collections.abc import Sequence
from hashlib import sha256

_SIZE = 100


def _key(qid: str, purpose: str, position: int) -> bytes:
    return sha256(f"matched-v1:{purpose}:{position}:{qid}".encode()).digest()


def groups(qid: str, schedule: int = 0) -> list[tuple[int, int, int, int]]:
    """Return original positions in slot order for the primary or sensitivity run."""
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError("Expected a nonempty query ID")
    if type(schedule) is not int or schedule not in (0, 1):
        raise ValueError("Expected schedule 0 or 1")
    shuffled = sorted(range(_SIZE), key=lambda i: _key(qid, f"shuffle-{schedule}", i))
    # Each column is a rotation. Offsets 0 and 1 connect the entire cycle,
    # and distinct directed differences modulo 100 prevent repeat opponents.
    rows = [
        (
            i,
            shuffled[(n + 1) % _SIZE],
            shuffled[(n + 11) % _SIZE],
            shuffled[(n + 35) % _SIZE],
        )
        for n, i in enumerate(shuffled)
    ]
    if any(sorted(slot) != list(range(_SIZE)) for slot in zip(*rows, strict=True)):
        raise ValueError("Incomplete slot coverage")
    return rows


def aggregate(
    qid: str, orders: Sequence[Sequence[int]], schedule: int = 0
) -> list[int]:
    """Rank by mean normalized Borda, accepting one best-first order per row."""
    rows = groups(qid, schedule)
    if not isinstance(orders, Sequence) or len(orders) != _SIZE:
        raise ValueError("Expected 100 orders")
    points = [0] * _SIZE
    for n, (row, order) in enumerate(zip(rows, orders, strict=True)):
        if (
            not isinstance(order, Sequence)
            or len(order) != 4
            or any(type(i) is not int for i in order)
            or set(order) != set(row)
        ):
            raise ValueError(f"Invalid permutation for group {n}")
        for rank, i in enumerate(order):
            points[i] += 3 - rank
    # Every position has denominator 4 * 3. Keep exact ties across schedules.
    return sorted(range(_SIZE), key=lambda i: (-points[i], _key(qid, "tie", i)))
