"""Derive an item-only shared-fan matrix from pinned historical ratings."""

import json
import sqlite3
from contextlib import closing
from math import log1p, sqrt

from evals.retrieval.graph_replay import CACHE
from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines
from evals.retrieval.ratings_graph import REVISION, load_graph
from tsugimi.recommend import Ranker

from .assets import digest
from .plot_features import CATALOG

DIR = ROOT / "cf-fusion-v1"
COUNTS = DIR / "counts.npy"
MANIFEST = DIR / "graph.json"
GRAPH_ID = "7a210a4a31b7a6d2f73acdd11a4def7501542071f9c2b1448cbd4996eac3bfaa"


def engine():
    db = ROOT / "research.sqlite"
    if digest(db) != CATALOG or digest(INPUT) != SOURCE:
        raise ValueError("Changed input")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        return Ranker(con)


def values(a, b, c):
    if not 0 <= c <= min(a, b):
        raise ValueError("Impossible overlap")
    if c < 10:
        return [0.0, 0.0, 1.0]
    return [c / sqrt(a * b) * c / (c + 50), log1p(c), 0.0]


def audience(counts, index, seed, item):
    if seed not in index or item not in index:
        return values(0, 0, 0)
    i, j = index[seed], index[item]
    return values(int(counts[i, i]), int(counts[j, j]), int(counts[i, j]))


def build():
    import numpy as np

    DIR.mkdir(mode=0o700, exist_ok=True)
    if any(DIR.iterdir()):
        raise FileExistsError(DIR)
    x, ids, _ = load_graph(CACHE, engine())
    n = len(ids)
    degree = np.asarray(x.sum(axis=0)).ravel()
    counts = np.lib.format.open_memmap(COUNTS, mode="w+", dtype="int32", shape=(n, n))
    # Bound memory independently of the number of training requests.
    for start in range(0, n, 256):
        chunk = slice(start, start + 256)
        counts[chunk] = (x[:, chunk].T.tocsr() @ x).toarray()
    if not np.array_equal(counts.diagonal(), degree) or not np.array_equal(
        counts, counts.T
    ):
        raise ValueError("Invalid shared-fan matrix")
    counts.flush()
    with MANIFEST.open("x") as f:
        json.dump(
            {
                "ids": ids,
                "sha": digest(COUNTS),
                "revision": REVISION,
                "catalog": CATALOG,
            },
            f,
        )
    data, index = load()
    first = lines(INPUT)[0]
    i, j = index[first["seed"]], index[first["ids"][0]]
    print(n, digest(COUNTS), int(data[i, i]), int(data[j, j]), int(data[i, j]))
    print(audience(data, index, first["seed"], first["ids"][0]))


def load():
    import numpy as np

    if digest(MANIFEST) != GRAPH_ID:
        raise ValueError("Changed mapping or graph digest")
    info = json.loads(MANIFEST.read_text())
    ids = info["ids"]
    if (
        info["revision"] != REVISION
        or info["catalog"] != CATALOG
        or info["sha"] != digest(COUNTS)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("Changed fan matrix")
    data = np.load(COUNTS, mmap_mode="r", allow_pickle=False)
    if data.shape != (len(ids), len(ids)) or data.dtype != np.int32:
        raise ValueError("Unexpected matrix")
    return data, {item: i for i, item in enumerate(ids)}


if __name__ == "__main__":
    build()
