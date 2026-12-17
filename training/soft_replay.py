"""Reproduce the single-request sensitivity study from recorded positive tags."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from tsugimi.intent import Intent

from . import discovery, experiment, incremental, query_rewrite, reference_search
from .supervision import DB, ROOT, SOURCES, digest, lines

PROFILES = {
    "studio": {"iyashikei": 1, "slice of life": 1},
    "generic": {"iyashikei": 2, "slice of life": 1, "slow-paced": 1},
    "policy": {"iyashikei": 2, "slow-paced": 1},
}
CAPS = (0.65, 0.10)


def coverage(features, weights, cap):
    if cap not in CAPS or not weights or any(v <= 0 for v in weights.values()):
        raise ValueError("Expected a positive profile and known cap")
    return (
        cap
        * sum(v for k, v in weights.items() if k in features)
        / sum(weights.values())
    )


def retrieve(engine, query, work, profile, cap, vector):
    local = reference_search.extend(engine, work, vector)
    local.vectors[-1] = {
        k: (cap / 0.65) * v / sum(profile.values()) for k, v in profile.items()
    }
    local.postings = {
        t: [(i, 1.0) for i in engine.by_feature.get(t, ())] for t in profile
    }
    hits = local._rank(Intent("similar", (-1,), (), ()), "anime", 100, query)
    return [h["id"] for h in hits]


def rerank(engine, work, ids, profile, cap):
    def adjusted(features, requested):
        if requested != list(profile):
            raise ValueError("Wrong profile")
        return coverage(features, profile, cap) / 0.65

    job = incremental.virtual(work["description"], ids, list(profile))
    # Scoped to this offline process. Keep all other tuned inputs unchanged.
    with patch.object(discovery, "coverage", adjusted):
        return incremental.score(engine, job)


def run(path, rank):
    case, old, _ = next(incremental.inputs())
    q = case["query"]
    work, include, exclude = discovery.profile(q)
    if q != "animes that are chill and comfy" or include or exclude:
        raise ValueError("Unexpected query")
    work.update(id=-1, title=None)
    if rank:
        import torch

        torch.set_num_threads(2)
        for file in (DB, ROOT / "vectors.npz"):
            if digest(file) != SOURCES[file]:
                raise ValueError("Catalog drift")
        ids, matrix = experiment.load(ROOT / "vectors.npz", DB)
        ch = experiment.SemanticChannel(ids, matrix, None, {})
        with closing(
            sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)
        ) as con:
            engine = experiment.Ranker(con, method="hybrid", channel=ch)
        pools = json.loads(path.read_text())
        expected = lines(incremental.OUT / "full.jsonl")[0]["ranked"]["studio"]
    else:
        engine = query_rewrite.load_engine()
        vector = engine.channel.encoder.encode_queries([work["description"]])[0]
        pools = {}
    for name, profile in PROFILES.items():
        for cap in CAPS:
            key = f"{name}-{cap}"
            if not rank:
                pools[key] = retrieve(engine, q, work, profile, cap, vector)
            ids = pools[key]
            if len(ids) != 100 or (
                name == "studio" and cap == 0.65 and ids != old["ids"]
            ):
                raise ValueError("Shortlist mismatch")
            if rank:
                order = rerank(engine, work, ids, profile, cap)
                if name == "studio" and cap == 0.65 and order != expected:
                    raise ValueError("Ranking mismatch")
                print(json.dumps({"profile": key, "rank": order}), flush=True)
    if not rank:
        with path.open("x") as f:
            json.dump(pools, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--rank", action="store_true")
    args = p.parse_args()
    run(args.path, args.rank)
