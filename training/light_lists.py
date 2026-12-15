"""Four-item sequence targets and a bottom-up top-100 reranking pass."""

import json

STARTS = tuple(range(96, -1, -2))


def render(query, cards):
    if len(cards) != 4:
        raise ValueError("Need four cards")
    query = query.replace("<", r"\u003c")
    docs = [
        json.dumps(
            {"title": t, "genres": g}, ensure_ascii=False, separators=(",", ":")
        ).replace("<", r"\u003c")
        for t, g in cards
    ]
    body = "\n".join(f"[{i}]: {d}" for i, d in enumerate(docs, 1))
    return f"<|im_start|>user\nQuery: {query}\n\nRank these passages from most to least relevant:\n{body}\n\nRanking:<|im_end|>\n<|im_start|>assistant\n["


def split(row, order, side):
    target = row["targets"][side]
    if sorted(order) != list(range(8)) or sorted(target) != list(range(8)):
        raise ValueError("Invalid ordering")
    for group in [order[:4], order[4:]]:
        yield (
            render(row["query"], [row["cards"][i] for i in group]),
            [group.index(i) for i in target if i in group],
        )


def apply_window(order, pos, permutation):
    if len(order) != 100 or pos not in STARTS or sorted(permutation) != list(range(4)):
        raise ValueError("Invalid window")
    order[pos : pos + 4] = [order[pos + i] for i in permutation]


def replay(windows):
    order = list(range(100))
    for pos, perm in zip(STARTS, windows, strict=True):
        apply_window(order, pos, perm)
    return order
