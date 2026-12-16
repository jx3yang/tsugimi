"""Build an offline, item-only shortlist for the two direct audience methods."""

import os
import sqlite3
from contextlib import closing
from importlib import import_module
from tempfile import NamedTemporaryFile

from tsugimi.recommend import Ranker

from .expansion import CATALOG
from .graph_replay import CACHE, direct_scores, shortlist
from .jina_snapshot import ROOT
from .learn import digest
from .ratings_graph import REVISION, direct, load_graph

INDEX = ROOT / "audience-v1.npz"
METHODS = ("shrunk", "penalized")
RECIPE = "direct-v1:" + REVISION


def build(engine, x, ids, batch=128):
    np = import_module("numpy")
    # 100 distinct base families can hide at most 100 of these 120.
    tables = {m: np.zeros((len(ids), 120), dtype=np.int64) for m in METHODS}
    for start in range(0, len(ids), batch):
        cols = np.arange(start, min(start + batch, len(ids)))
        degree, common, first = direct(x, cols)
        if not np.allclose(first.sum(axis=1), 1, rtol=0, atol=1e-9):
            raise ValueError("Invalid audience walk")
        for j, col in enumerate(cols):
            values = direct_scores(degree, common[j], first[j], col)
            for method in METHODS:
                ranked = shortlist(
                    engine,
                    ids[col],
                    zip(ids, values[method].tolist(), strict=True),
                    [],
                    limit=120,
                )["ids"]
                tables[method][col, : len(ranked)] = ranked
    return tables


def main():
    np = import_module("numpy")
    db = ROOT / "research.sqlite"
    if INDEX.exists() or digest(db) != CATALOG:
        raise ValueError("Need pinned catalog and unused audience-v1.npz path")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        engine = Ranker(con)
        x, ids, _ = load_graph(CACHE, engine)
        tables = build(engine, x, ids)
    with NamedTemporaryFile(dir=ROOT) as temp:
        np.savez_compressed(temp, ids=ids, catalog=CATALOG, recipe=RECIPE, **tables)
        temp.flush()
        os.link(temp.name, INDEX)
    print("Indexed", len(ids), "titles", digest(INDEX))


if __name__ == "__main__":
    main()
