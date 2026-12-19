"""Balanced residual quantization and append-only semantic addresses."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


def distances(x, centers):
    return (x * x).sum(1)[:, None] + (centers * centers).sum(1) - 2 * (x @ centers.T)


def partition(x, centers):
    """Centroids take turns choosing their nearest remaining rows in ID order."""
    n, k = len(x), len(centers)
    labels = np.full(n, -1)
    for j, order in enumerate(distances(x, centers).T.argsort(kind="stable")):
        size = n // k + int(j < n % k)
        labels[order[labels[order] < 0][:size]] = j
    return labels


def matrix(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("Invalid work vectors")
    return x


@dataclass(frozen=True)
class Quantizer:
    centers: np.ndarray
    iterations: tuple[int, ...]

    @classmethod
    def fit(cls, x, width, seed=11, limit=512):
        residual = matrix(x).copy()
        if not 2 <= width <= len(x) or limit < 1:
            raise ValueError("Invalid width or iteration budget")
        rng = np.random.default_rng(seed)
        levels = []
        assignments = []
        iterations = []
        for _ in range(3):
            centers = residual[rng.choice(len(x), width, replace=False)]
            previous = None
            for step in range(1, limit + 1):
                codes = partition(residual, centers)
                if np.array_equal(previous, codes):
                    break
                previous = codes
                centers = np.stack([residual[codes == j].mean(0) for j in range(width)])
            else:
                raise ValueError("Balanced assignments did not converge")
            residual -= centers[codes]
            levels.append(centers)
            assignments.append(codes)
            iterations.append(step)
        return cls(np.stack(levels), tuple(iterations)), np.stack(assignments, axis=1)

    def assign(self, x):
        residual = matrix(x).copy()
        paths = []
        for level in self.centers:
            code = distances(residual, level).argmin(1)
            residual -= level[code]
            paths.append(code)
        return np.stack(paths, axis=1)

    def reconstruct(self, codes):
        codes = np.asarray(codes)
        if (
            codes.ndim != 2
            or codes.shape[1] != 3
            or not np.issubdtype(codes.dtype, np.integer)
            or (codes < 0).any()
            or (codes >= self.centers.shape[1]).any()
        ):
            raise ValueError("Invalid reconstruction paths")
        return self.centers[np.arange(3), codes].sum(1)

    def unique(self, x, codes, locked=()):
        """Keep first claims. Search all centroid sums only on collision."""
        x = matrix(x)
        k = self.centers.shape[1]
        shape = (k, k, k)
        used = np.zeros(shape, dtype=bool)
        for path in locked:
            key = tuple(path)
            if len(key) != 3 or any(j < 0 or j >= k for j in key) or used[key]:
                raise ValueError("Invalid locked address")
            used[key] = True
        if used.sum() + len(x) > used.size:
            raise ValueError("SID capacity exceeded")
        result = np.array(codes, copy=True)
        if (
            result.shape != (len(x), 3)
            or not np.issubdtype(result.dtype, np.integer)
            or (result < 0).any()
            or (result >= k).any()
        ):
            raise ValueError("Invalid candidate address")
        # ||x-a-b-c||² up to a row constant. Avoid allocating K³ × D.
        a, b, c = self.centers
        cross = 2 * (
            (a @ b.T)[:, :, None] + (a @ c.T)[:, None, :] + (b @ c.T)[None, :, :]
        )
        da, db, dc = [distances(x, centers) for centers in self.centers]
        for i, row in enumerate(result):
            if used[tuple(row)]:
                scores = (
                    cross
                    + da[i, :, None, None]
                    + db[i, None, :, None]
                    + dc[i, None, None, :]
                )
                scores[used] = np.inf
                row[:] = np.unravel_index(scores.argmin(), shape)
            used[tuple(row)] = True
        return result


class Trie:
    """Construct the decoding mask only from the request's eligible works."""

    def __init__(self, ids, codes, width):
        self.paths = {}
        self.width = width
        children = defaultdict(set)
        leaves = defaultdict(list)
        for i, row in zip(ids, codes, strict=True):
            path = tuple(row)
            if (
                i in self.paths
                or len(path) != 3
                or any(
                    not isinstance(j, (int, np.integer)) or not 0 <= j < width
                    for j in path
                )
            ):
                raise ValueError("Invalid address")
            self.paths[i] = path
            for level, token in enumerate(path):
                children[path[:level]].add(token)
            leaves[path].append(i)
        self.children = {p: tuple(sorted(values)) for p, values in children.items()}
        self.leaves = {p: tuple(sorted(values)) for p, values in leaves.items()}

    def allowed(self, prefix):
        return self.children.get(tuple(prefix), ())

    def members(self, path):
        return self.leaves.get(tuple(path), ())

    def restrict(self, eligible, family, excluded, upcoming):
        ids = [i for i in self.paths if i in eligible and family[i] not in excluded]
        present = {family[i] for i in ids if i not in upcoming}
        keep = [i for i in ids if i not in upcoming or family[i] not in present]
        return Trie(keep, [self.paths[i] for i in keep], self.width)


def shuffled(codes, fit_count, seed):
    """Ablate prefix meaning without crossing the fit/index boundary."""
    if not 0 < fit_count <= len(codes):
        raise ValueError("Invalid fit boundary")
    rng = np.random.default_rng(seed)
    return np.vstack(
        (rng.permutation(codes[:fit_count]), rng.permutation(codes[fit_count:]))
    )
