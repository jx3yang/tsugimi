"""Per-request metrics. Keep unjudged works distinct from zero grades."""

from math import log2


def score(ids: list[int], grades: dict[int, int]) -> dict[str, float]:
    if len(ids) != len(set(ids)) or any(g not in (0, 1, 2) for g in grades.values()):
        raise ValueError("duplicate results or invalid grade")
    if any(i not in grades for i in ids[:10]):
        raise ValueError("unjudged top ten")
    positives = {i for i, g in grades.items() if g > 0}
    if not positives:
        raise ValueError("score no-match requests separately")

    def dcg(values: list[int]) -> float:
        return sum((2**g - 1) / log2(pos + 2) for pos, g in enumerate(values[:10]))

    return {
        "ndcg@10": dcg([grades[i] for i in ids[:10]])
        / dcg(sorted(grades.values(), reverse=True)),
        "recall@100": len(positives.intersection(ids[:100])) / len(positives),
        "mrr@10": next(
            (1 / r for r, i in enumerate(ids[:10], 1) if i in positives), 0.0
        ),
        "hit@1": float(bool(ids and ids[0] in positives)),
    }
