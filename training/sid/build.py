"""Build and verify research-only SID bundles on frozen title splits."""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import supervision as s
from .index import Quantizer, Trie
from .splits import fingerprint, manifest, prepare, replay

VERSION = "sid-v1-stable"
SEED = 11


def neighbors(x):
    # Ten nearest other works for an evenly spaced sample of up to 256 anchors.
    anchor = np.linspace(0, len(x) - 1, min(len(x), 256), dtype=int)
    scores = x[anchor] @ x.T
    scores[np.arange(len(anchor)), anchor] = -np.inf
    return anchor, np.argsort(-scores, kind="stable")[:, :10]


def diagnostics(ids, codes, model, x, near, fit_count):
    tree = Trie(ids, codes, model.centers.shape[1])
    for i, path in tree.paths.items():
        if i not in tree.members(path) or any(
            t not in tree.allowed(path[:j]) for j, t in enumerate(path)
        ):
            raise ValueError("Unreachable work")
    sizes = [len(v) for v in tree.leaves.values()]
    a, b = near
    matches = np.logical_and.accumulate(codes[a, None, :] == codes[b], axis=2)
    seen = set(map(tuple, codes[:fit_count]))
    return {
        "paths": len(sizes),
        "largest": max(sizes),
        "shared_works": sum(n for n in sizes if n > 1),
        "tokens": [len(set(row)) for row in codes.T],
        "prefix_retention": matches.mean((0, 1)).tolist(),
        "unseen_paths": sum(tuple(p) not in seen for p in codes[fit_count:]),
        "mean_squared_distance": float(
            np.square(x - model.reconstruct(codes)).sum(1).mean()
        ),
    }


def variants(x, n, width):
    model, fit = Quantizer.fit(x[:n], width, seed=SEED)
    held = model.assign(x[n:])
    yield f"shared-{width}", model, np.vstack((fit, held))
    if width == 32:
        locked = model.unique(x[:n], fit)
        appended = model.unique(x[n:], held, locked)
        yield "unique-32", model, np.vstack((locked, appended))


def address_order(group):
    fit = group["fit_ids"]
    return fit + sorted(set(group["index_ids"]) - set(fit))


def save_scope(directory, engine, group):
    directory.mkdir(mode=0o700)
    ids = address_order(group)
    n = len(group["fit_ids"])
    channel = engine.channel
    x = channel.matrix[[channel.positions[i] for i in ids]].astype(np.float64)
    if x.shape != (len(ids), 384) or not np.allclose(np.linalg.norm(x, axis=1), 1):
        raise ValueError("Invalid catalog vectors")
    near = neighbors(x)
    report = {}
    for width in (16, 32):
        for name, model, codes in variants(x, n, width):
            stats = diagnostics(ids, codes, model, x, near, n)
            if name == "unique-32" and stats["shared_works"]:
                raise ValueError("Unique assignment collision")
            for level in codes[:n].T:
                counts = np.bincount(level, minlength=width)
                if name.startswith("shared") and np.ptp(counts) > 1:
                    raise ValueError("Unbalanced fit")
            path = directory / f"{name}.npz"
            np.savez(
                path,
                centers=model.centers,
                iterations=model.iterations,
                ids=ids,
                codes=codes,
                fit_count=n,
            )
            report[name] = {
                "stats": stats,
                "sha256": s.digest(path),
                "iterations": model.iterations,
            }
    return report


def load(directory, scope, group, name, *, fit):
    """Pin the caller's scope before exposing either fit or evaluation paths."""
    report = json.loads((directory / "manifest.json").read_text())
    if (
        report["version"] != VERSION
        or report["seed"] != SEED
        or report["scopes"][scope]["digest"] != fingerprint(group)
        or report["vectors"] != s.SOURCES[s.ROOT / "vectors.npz"]
    ):
        raise ValueError("SID bundle mismatch")
    info = report["indices"][scope][name]
    path = directory / scope / f"{name}.npz"
    if s.digest(path) != info["sha256"]:
        raise ValueError("SID file drift")
    with np.load(path, allow_pickle=False) as data:
        model = Quantizer(data["centers"], tuple(data["iterations"]))
        n = len(group["fit_ids"])
        if int(data["fit_count"]) != n or data["ids"].tolist() != address_order(group):
            raise ValueError("SID membership drift")
        stop = n if fit else None
        tree = Trie(
            data["ids"][:stop].tolist(),
            data["codes"][:stop].tolist(),
            model.centers.shape[1],
        )
    return model, tree


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Check scope, checksums and membership without repeating Hybrid or fitting",
    )
    args = p.parse_args()
    directory = args.directory
    engine, scopes = prepare()
    summary = manifest(scopes)
    if not args.verify:
        directory.mkdir(mode=0o700)
        report = {
            "version": VERSION,
            "vectors": s.SOURCES[s.ROOT / "vectors.npz"],
            "seed": SEED,
            "numpy": np.__version__,
            "scopes": summary,
            "hybrid": replay(engine, scopes["outer"]),
            "indices": {},
        }
        for scope, group in scopes.items():
            report["indices"][scope] = save_scope(directory / scope, engine, group)
        (directory / "manifest.json").write_text(json.dumps(report, indent=2))
    for scope, group in scopes.items():
        for name in ("shared-16", "shared-32", "unique-32"):
            _, small = load(directory, scope, group, name, fit=True)
            _, full = load(directory, scope, group, name, fit=False)
            if not small.paths.items() <= full.paths.items() or set(full.paths) != set(
                group["index_ids"]
            ):
                raise ValueError("Changed fit assignments or catalog coverage")
    print("Verified", len(scopes), "scopes in", directory)


if __name__ == "__main__":
    main()
