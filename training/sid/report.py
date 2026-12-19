"""Measure SID structure and held path support without training a decoder."""

import argparse
import json
from pathlib import Path

import numpy as np

from .build import SEED, load, neighbors
from .index import partition, shuffled
from .splits import prepare


def structure(codes, n, near):
    a, b = near

    def retention(x):
        match = np.logical_and.accumulate(x[a, None, :] == x[b], axis=2)
        return match.mean((0, 1)).tolist()

    support = []
    for depth in (1, 2, 3):
        seen = set(map(tuple, codes[:n, :depth]))
        support.append(sum(tuple(row) in seen for row in codes[n:, :depth]))
    return {
        "appended": len(codes) - n,
        "seen_prefix": support,
        "overlap": retention(codes),
        "shuffled": retention(shuffled(codes, n, SEED)),
    }


def changes(x, codes, model):
    """One extra assignment per level, holding upstream fit codes fixed."""
    residual = x.copy()
    counts = []
    for level, centers in enumerate(model.centers):
        fitted = codes[:, level]
        counts.append(int((partition(residual, centers) != fitted).sum()))
        residual -= centers[fitted]
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    engine, scopes = prepare()
    ch = engine.channel
    for scope, group in scopes.items():
        for name in ("shared-16", "shared-32", "unique-32"):
            model, tree = load(args.directory, scope, group, name, fit=False)
            x = ch.matrix[[ch.positions[i] for i in tree.paths]].astype(np.float64)
            codes = np.array(list(tree.paths.values()))
            result = structure(codes, len(group["fit_ids"]), neighbors(x))
            if name.startswith("shared"):
                n = len(group["fit_ids"])
                result["changed_next_step"] = changes(x[:n], codes[:n], model)
            print(json.dumps({"scope": scope, "index": name, **result}))


if __name__ == "__main__":
    main()
