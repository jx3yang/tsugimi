"""Anonymous three-like profiles held out before family support filtering."""

import json
import sqlite3
from contextlib import closing
from importlib import import_module
from math import log2
from pathlib import Path
from statistics import fmean

from tsugimi.recommend import Ranker

from .compare_students import paired
from .expansion import CATALOG
from .jina_snapshot import ROOT
from .learn import digest
from .ratings_graph import load_graph


def collapse(x, groups):
    """Project eligible works to distinct families, dropping ineligible columns."""
    np = import_module("numpy")
    sparse = import_module("scipy.sparse")
    families = sorted({g for g in groups if g is not None})
    lookup = {g: i for i, g in enumerate(families)}
    keep = [i for i, g in enumerate(groups) if g is not None]
    projection = sparse.csr_matrix(
        (np.ones(len(keep), dtype=np.int32), (keep, [lookup[groups[i]] for i in keep])),
        shape=(len(groups), len(families)),
    )
    matrix = (x @ projection).tocsr()
    matrix.data.fill(1)
    matrix.sort_indices()
    return matrix


def partition(matrix, count=256, minimum=10):
    np = import_module("numpy")
    rng = np.random.Generator(np.random.PCG64(42))
    degree = np.diff(matrix.indptr)
    order = rng.permutation(len(degree))
    held = order[degree[order] >= 4][:count]
    if len(held) != count or count <= 0 or minimum <= 0:
        raise ValueError("Invalid holdout or support threshold")
    cases = []
    for i in held:
        liked = matrix.indices[matrix.indptr[i] : matrix.indptr[i + 1]]
        seeds = rng.choice(liked, size=3, replace=False)
        cases.append((seeds, set(liked) - set(seeds)))
    keep = np.ones(len(degree), dtype=bool)
    keep[held] = False
    train = matrix[keep]
    support = np.bincount(train.indices, minlength=train.shape[1])
    train.data[support[train.indices] < minimum] = 0
    train.eliminate_zeros()
    return train, cases


def vote(train, by_family, degrees, seeds, limit=50):
    np = import_module("numpy")
    # Only read the postings of the three references, then gather positive voters.
    voters, shared = np.unique(by_family[:, seeds].indices, return_counts=True)
    similarity = shared / np.sqrt(3.0 * degrees[voters])
    order = np.argsort(-similarity, kind="stable")
    selected = order[:limit]
    # Post-hoc diagnostic. Exact three-like matches can have no unseen votes.
    eligible = order[degrees[voters[order]] > shared[order]][:limit]
    return {
        "all": train[voters].T @ similarity,
        "nearest": train[voters[selected]].T @ similarity[selected],
        "eligible": train[voters[eligible]].T @ similarity[eligible],
    }


def rank(scores, seeds):
    np = import_module("numpy")
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid scores")
    valid = scores > 0
    valid[seeds] = False
    ids = np.flatnonzero(valid)
    return ids[np.argsort(-scores[ids], kind="stable")[:100]]


def measure(order, targets):
    hits = [int(i in targets) for i in order]
    weights = [1 / log2(i + 2) for i in range(10)]
    return {
        "recall@100": sum(hits) / len(targets),
        "recall@10": sum(hits[:10]) / len(targets),
        "ndcg@10": sum(w * h for w, h in zip(weights, hits))
        / sum(weights[: len(targets)]),
        "empty": int(not hits),
        "underfilled": int(len(hits) < 100),
    }


def evaluate(train, cases):
    np = import_module("numpy")
    by_family = train.tocsc()
    degrees = np.diff(train.indptr)
    popularity = np.diff(by_family.indptr)
    results: dict[str, list[dict]] = {
        "popularity": [],
        "all": [],
        "nearest": [],
        "eligible": [],
    }
    for seeds, targets in cases:
        votes = vote(train, by_family, degrees, seeds)
        for name, values in {"popularity": popularity, **votes}.items():
            results[name].append(measure(rank(values, seeds), targets))
    recalls = {
        name: [row["recall@100"] for row in rows] for name, rows in results.items()
    }
    return {
        "profiles": len(cases),
        "training_viewers_with_likes": int(np.count_nonzero(degrees)),
        "supported_families": int(np.count_nonzero(popularity)),
        "unsupported_references": sum(
            int((popularity[s] == 0).sum()) for s, _ in cases
        ),
        "targets": sum(len(t) for _, t in cases),
        "unsupported_targets": sum(
            int(popularity[i] == 0) for _, t in cases for i in t
        ),
        "methods": {
            name: {
                key: (sum if key in {"empty", "underfilled"} else fmean)(
                    row[key] for row in rows
                )
                for key in rows[0]
            }
            for name, rows in results.items()
        },
        "recall@100_deltas": {
            f"{a}_minus_{b}": paired(recalls[a], recalls[b])
            for a, b in (
                ("nearest", "all"),
                ("eligible", "nearest"),
                ("nearest", "popularity"),
                ("all", "popularity"),
            )
        },
    }


def main():
    db = ROOT / "research.sqlite"
    if digest(db) != CATALOG:
        raise ValueError("Unexpected catalog")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        engine = Ranker(con)
        x, ids, _ = load_graph(Path(".cache/ratings"), engine, min_support=1)
        groups = [
            engine.family[i]
            if engine.works[i]["kind"] == "anime"
            and engine.works[i]["metadata"].get("status") in {"ONGOING", "FINISHED"}
            else None
            for i in ids
        ]
        matrix = collapse(x, groups)
        del x
    train, cases = partition(matrix)
    del matrix
    print(json.dumps(evaluate(train, cases), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
