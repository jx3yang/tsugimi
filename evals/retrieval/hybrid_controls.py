"""Isolate hybrid signals while keeping each query's 100 choices fixed."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tsugimi.research import Settings

from .deep_rerank import evaluate, freeze
from .feedback import edges


def controls(ids, meta, dense, prior, rating):
    def rank(score):
        # Match the original smaller-ID tie break without leaking hybrid order.
        return sorted(ids, key=lambda i: (-score(i), i))

    return {
        "hybrid": ids,
        "unrestricted": rank(lambda i: 0.65 * meta[i] + 0.35 * dense[i] + prior[i]),
        "no_prior": rank(lambda i: 0.65 * meta[i] + 0.35 * dense[i]),
        "no_rating": rank(
            lambda i: 0.65 * meta[i] + 0.35 * dense[i] + prior[i] - rating[i]
        ),
        "no_entry": rank(lambda i: 0.65 * meta[i] + 0.35 * dense[i] + rating[i]),
        "metadata": rank(meta.__getitem__),
        "dense": rank(dense.__getitem__),
        "prior": rank(prior.__getitem__),
        "metadata_prior": rank(lambda i: 0.65 * meta[i] + prior[i]),
        "dense_prior": rank(lambda i: 0.35 * dense[i] + prior[i]),
    }


def report(root, db):
    engine = Settings("hybrid").ranker(db, root / "research.sqlite")
    rows = freeze(root, engine)
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    ranks: dict[str, list] = {}
    for r in rows:
        seed = r["seed"]
        ids = r["ids"]
        if [h["id"] for h in engine.query(r["query"], "anime", 100)["hits"]] != ids:
            raise ValueError("Unable to reproduce frozen retrieval")
        meta = {
            i: sum(
                v * engine.vectors[i].get(t, 0.0)
                for t, v in engine.vectors[seed].items()
            )
            for i in ids
        }
        channel = engine.channel
        assert channel is not None
        m = channel.matrix
        dense = channel.np.einsum(
            "ij,j->i",
            m[[channel.positions[i] for i in ids]],
            m[channel.positions[seed]],
        )
        rating = {}
        for i in ids:
            raw = engine.works[i].get("metadata", {}).get("score") or {}
            rating[i] = 0.11 * max(
                0, min(1, ((raw.get("arithmeticMean") or 6) - 5) / 4)
            )
        runs = controls(
            ids, meta, dict(zip(ids, dense.tolist(), strict=True)), engine.prior, rating
        )
        if [i for i in runs["unrestricted"] if i not in engine.upcoming] != [
            i for i in ids if i not in engine.upcoming
        ]:
            raise ValueError("Component reconstruction changed released order")
        for k, v in runs.items():
            ranks.setdefault(k, []).append(v)
    return evaluate(rows, ranks, votes, engine.family)


if __name__ == "__main__":
    root = Path(".tsugimi")
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as con:
        print(json.dumps(report(root, con), indent=2))
