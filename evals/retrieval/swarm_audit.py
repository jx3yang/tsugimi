"""Replay private community features and observations independently."""

import csv
import json
import sqlite3
from contextlib import closing
from importlib import import_module

from .swarm_audit_data import RAW, ROOT, read


def catalog():
    with closing(
        sqlite3.connect("file:.tsugimi/research.sqlite?mode=ro", uri=True)
    ) as db:
        works = {k: json.loads(b) for k, b in db.execute("SELECT id,body FROM works")}
    mal = {w["mal_id"]: i for i, w in works.items() if w.get("mal_id")}
    return mal


def audience(mal):
    np = import_module("numpy")
    sparse = import_module("scipy.sparse")
    index = np.zeros(20238, dtype=np.int32)
    with (RAW / "animes.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            index[int(row["animeID"])] = mal.get(
                int(row["mal_url"].rstrip("/").split("/")[-1]), 0
            )
    a = np.load(RAW / "ratings.npy", mmap_mode="r")
    parts: list[tuple[int, int, int, int]] = []
    start = 0
    while start < len(a):
        end = min(start + 500000, len(a))
        while end < len(a) and a[end, 0] == a[end - 1, 0]:
            end += 1
        lo = int(a[start:end, 0].min())
        hi = int(a[start:end, 0].max())
        while parts and lo <= parts[-1][3]:
            start, _, previous, high = parts.pop()
            lo, hi = min(lo, previous), max(hi, high)
        parts.append((start, end, lo, hi))
        start = end
    users, items = [], []
    for start, end, lo, hi in parts:
        u, i, r = a[start:end].T
        keys = (u.astype(np.int64) << 16) + i
        order = np.argsort(keys)
        distinct = np.diff(keys[order]) != 0
        unique = order[np.r_[True, distinct] & np.r_[distinct, True]]
        positive = unique[r[unique] > 0]
        keep = positive[(r[positive] >= 8) & (index[i[positive]] > 0)]
        degree = np.bincount(u[positive] - lo, minlength=hi - lo + 1)
        ok = keep[degree[u[keep] - lo] <= 200]
        users.append(u[ok])
        items.append(index[i[ok]])
    item = np.concatenate(items)
    user = np.concatenate(users)
    return sparse.csr_matrix(
        (np.ones(len(item), dtype=np.int32), (item, user)),
        shape=(int(index.max()) + 1, 1774523),
    )


def audit():
    np = import_module("numpy")
    graph = audience(catalog())
    folder = ROOT / "cf-fusion-v1"
    ids = json.loads((folder / "graph.json").read_text())["ids"]
    assert sorted(ids) == np.flatnonzero(graph.getnnz(axis=1) >= 10).tolist()
    observed = np.load(folder / "counts.npy", mmap_mode="r")
    selected = graph[ids]
    assert observed.shape == (len(ids), len(ids))
    for lo in range(0, len(ids), 128):
        expected = (selected[lo : lo + 128] @ selected.T).toarray()
        np.testing.assert_array_equal(expected, observed[lo : lo + 128])
    first = read("deep-scale-v1/inputs.jsonl")[0]
    a, b = ids.index(first["seed"]), ids.index(first["ids"][0])
    print("first pair", observed[a, a], observed[b, b], observed[a, b])
    print("shared counts verified", observed.size)


if __name__ == "__main__":
    audit()
