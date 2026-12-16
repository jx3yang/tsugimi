"""Audit the July 2025 MRamazan archive and compute anonymous graph walks."""

import csv
import re
from collections import Counter
from importlib import import_module
from pathlib import Path

from .learn import digest

REVISION = "6d0f78003440a90ca9a417389f13c47387f0c942"
FILES = {
    "animes.csv": "5bec78930e6e7633156046338947954c7e619d9615116bec13d9fc4e04221175",
    "ratings.npy": "84145bf960bbe5ceccd4adc26dee02d00aab29a1f4d826ce0d29cbe914f0a2ce",
}
USERS = 1_774_522
TITLES = 20_237
ROWS = 148_170_496


def crosswalk(rows, mapping):
    links = {}
    seen = set()
    for row in rows:
        key = int(row["animeID"])
        url = re.fullmatch(r"https://myanimelist.net/anime/(\d+)/?", row["mal_url"])
        if not url or key in links or int(url[1]) in seen:
            raise ValueError("Missing or ambiguous title link")
        seen.add(int(url[1]))
        links[key] = mapping.get(int(url[1]))
    if set(links) != set(range(1, len(links) + 1)):
        raise ValueError("Non-contiguous source title IDs")
    return links


def blocks(rows, size=1_000_000):
    """Merge overlapping viewer ranges before sorting, then preserve whole profiles."""
    np = import_module("numpy")
    windows: list[tuple[int, int, int, int]] = []
    start = 0
    while start < len(rows):
        end = min(start + size, len(rows))
        while end < len(rows) and rows[end, 0] == rows[end - 1, 0]:
            end += 1
        user = rows[start:end, 0]
        low, high = int(user.min()), int(user.max())
        while windows and windows[-1][3] >= low:
            start, _, prev_low, prev_high = windows.pop()
            low, high = min(low, prev_low), max(high, prev_high)
        windows.append((start, end, low, high))
        start = end
    for start, end, _, _ in windows:
        batch = rows[start:end]
        if np.any(batch[1:, 0] < batch[:-1, 0]):
            batch = batch[batch[:, 0].argsort()]
        a = 0
        while a < len(batch):
            b = min(a + size, len(batch))
            while b < len(batch) and batch[b, 0] == batch[b - 1, 0]:
                b += 1
            yield batch[a:b]
            a = b


def clean(chunk, keep, stats):
    np = import_module("numpy")
    user, item, rating = chunk.T
    if (
        user.min() < 1
        or np.any(user[1:] < user[:-1])
        or item.min() < 1
        or item.max() >= len(keep)
        or rating.min() < 0
        or rating.max() > 10
    ):
        raise ValueError("Invalid rating values or order")
    # Sort only the pair keys. Remove every occurrence of a repeated pair.
    keys = user.astype(np.int64) * len(keep) + item
    order = keys.argsort()
    sorted_keys = keys[order]
    repeats = sorted_keys[1:] == sorted_keys[:-1]
    valid = rating > 0
    valid[order[1:][repeats]] = False
    valid[order[:-1][repeats]] = False
    local = user - user[0]
    degree = np.bincount(local[valid], minlength=int(local[-1]) + 1)
    distinct = int(np.count_nonzero(user[1:] != user[:-1])) + 1
    stats.update(
        users=distinct,
        zeros=int((rating == 0).sum()),
        repeated_rows=int(
            repeats.sum() + np.count_nonzero(repeats & ~np.r_[False, repeats[:-1]])
        ),
        positive_unique=int(valid.sum()),
        excluded_profiles=int((degree > 200).sum()),
    )
    mask = valid & (degree[local] <= 200) & (rating >= 8) & keep[item]
    return user[mask] - 1, item[mask]


def load_graph(folder: Path, engine, *, min_support=10):
    np = import_module("numpy")
    sparse = import_module("scipy.sparse")
    if min_support < 1:
        raise ValueError("Support must be positive")
    for filename, expected in FILES.items():
        if digest(folder / filename) != expected:
            raise ValueError(f"Unverified {filename}")
    mapping = {w["mal_id"]: i for i, w in engine.works.items() if w.get("mal_id")}
    if len(mapping) != sum(bool(w.get("mal_id")) for w in engine.works.values()):
        raise ValueError("Ambiguous catalog mapping")
    with (folder / "animes.csv").open(encoding="utf8", newline="") as f:
        links = crosswalk(csv.DictReader(f), mapping)
    data = np.load(folder / "ratings.npy", mmap_mode="r", allow_pickle=False)
    if data.shape != (ROWS, 3) or data.dtype != "<i4" or len(links) != TITLES:
        raise ValueError("Unexpected archive layout")
    keep = np.array([links.get(i) is not None for i in range(TITLES + 1)])
    stats = Counter(rows=ROWS, mapped=int(keep.sum()))
    indices = []
    last = 0
    for chunk in blocks(data):
        if chunk[0, 0] <= last or chunk[-1, 0] > USERS:
            raise ValueError("Invalid user key")
        last = int(chunk[-1, 0])
        indices.append(clean(chunk, keep, stats))
    if stats["users"] != USERS:
        raise ValueError("Unexpected distinct viewer count")
    users, items = (np.concatenate(col) for col in zip(*indices, strict=True))
    del indices
    popular = np.flatnonzero(np.bincount(items) >= min_support)
    ids = [int(links[i]) for i in popular]
    remap = np.full(TITLES + 1, -1, dtype=np.int32)
    remap[popular] = np.arange(len(ids))
    items = remap[items]
    active = items >= 0
    x = sparse.csr_matrix(
        (np.ones(int(active.sum()), dtype=np.int32), (users[active], items[active])),
        shape=(USERS, len(ids)),
    )
    if x.nnz != active.sum() or x.max() != 1:
        raise ValueError("Non-binary graph")
    stats.update(
        likes=int(x.nnz),
        supported_items=len(ids),
        active_profiles=int(np.count_nonzero(np.diff(x.indptr))),
    )
    years = dict(sorted(Counter(str(engine.works[i].get("year")) for i in ids).items()))
    return x, ids, {**stats, "years": years}


def direct(x, columns):
    """Compute shared fan counts and one normalized item walk."""
    np = import_module("numpy")
    degree = np.asarray(x.sum(axis=0)).ravel()
    if (degree <= 0).any():
        raise ValueError("Empty graph column")
    inv = 1.0 / np.maximum(1, np.diff(x.indptr))
    seeds = x[:, columns]
    common = (seeds.T.tocsr() @ x).toarray().astype(float)
    first = (seeds.multiply(inv[:, None]).T.tocsr() @ x).toarray() / degree[
        columns, None
    ]
    return degree, common, first


def walks(x, columns, batch=32768):
    """Compute selected rows of P and P² without a user-user matrix."""
    np = import_module("numpy")
    degree, common, first = direct(x, columns)
    inv = 1.0 / np.maximum(1, np.diff(x.indptr))
    # qP D_i^-1 X^T D_u^-1 X, blocking the dense user × query intermediate.
    inputs = np.ascontiguousarray((first / degree).T)
    second = np.zeros_like(inputs)
    for start in range(0, x.shape[0], batch):
        piece = x[start : start + batch]
        votes = piece @ inputs
        votes *= inv[start : start + batch, None]
        second += piece.T @ votes
    for p in (first, second.T):
        if (
            not np.isfinite(p).all()
            or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, atol=1e-9, rtol=0)
        ):
            raise ValueError("Walk lost probability mass")
    return degree, common, first, second.T
