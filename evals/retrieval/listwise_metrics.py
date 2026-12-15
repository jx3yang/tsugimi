"""Order stability and community vote recovery on fixed candidate lists."""

from itertools import combinations
from math import comb
from statistics import fmean

from .feedback import recovery


def compare(
    original: list[int],
    ballots: list[list[int]],
    votes: dict[int, int],
    family: dict[int, int],
) -> dict:
    """Use complete unweighted ballots. Agreement is measured between ballots."""
    if not original or not ballots:
        raise ValueError("expected candidates and at least one ballot")
    n = len(original)
    for order in [original, *ballots]:
        if (
            len(order) != n
            or any(type(i) is not int or i <= 0 or i not in family for i in order)
            or len(set(order)) != n
            or set(order) != set(original)
        ):
            raise ValueError("each order must be a complete permutation of known IDs")
    if len({family[i] for i in original}) != n:
        raise ValueError("duplicate candidate family")
    if any(
        type(i) is not int or i not in family or type(v) is not int or v < 0
        for i, v in votes.items()
    ):
        raise ValueError("expected nonnegative counts for known work IDs")

    ranks = [{i: rank for rank, i in enumerate(order)} for order in ballots]
    # Minimizing the rank sum maximizes Borda points. Stable sort breaks ties.
    consensus = sorted(original, key=lambda i: sum(r[i] for r in ranks))
    taus = []
    overlaps = []
    for (left, a), (right, b) in combinations(zip(ballots, ranks), 2):
        if n > 1:
            inversions = sum(
                (a[i] < a[j]) != (b[i] < b[j]) for i, j in combinations(original, 2)
            )
            taus.append(1 - 2 * inversions / comb(n, 2))
        overlaps.append(len(set(left[:3]) & set(right[:3])) / min(n, 3))

    return {
        "consensus": consensus,
        "mean_pairwise_kendall_tau": fmean(taus) if taus else None,
        "top3_overlap": fmean(overlaps) if overlaps else None,
        "observed_vote_ndcg_before": recovery(original, votes, family)
        if any(votes.values())
        else None,
        "observed_vote_ndcg_after": recovery(consensus, votes, family)
        if any(votes.values())
        else None,
    }
