"""Swap frozen semantic scorers, holding metadata and fusion fixed."""

import argparse
import json
import sqlite3
from contextlib import closing
from math import isfinite
from pathlib import Path
from statistics import fmean

from training.ranker_assets import MODELS
from tsugimi.minilm import REVISION
from tsugimi.recommend import Ranker

from .ceiling import metrics
from .compare_students import paired
from .deep_rerank import freeze
from .feedback import edges
from .jina_ablation import rank
from .jina_snapshot import INPUT, MANIFEST, ROOT, SOURCE, cases, evidence
from .learn import digest
from .lm_student import lines, read


def midranks(values):
    """Twice the number below plus the number tied, excluding the item."""
    if not all(map(isfinite, values)):
        raise ValueError("Nonfinite head score")
    return [sum((x > y) + (x >= y) for y in values) - 1 for x in values]


def fuse(metadata, semantic):
    # Integer arithmetic avoids using floating-point error to break rank ties.
    return [
        65 * m + 35 * s
        for m, s in zip(midranks(metadata), midranks(semantic), strict=True)
    ]


def compare_heads(rows, parts, heads, votes, family):
    outcomes: dict[str, list[dict]] = {}
    for row in rows:
        qid = row["qid"]
        meta = [c["metadata"] for c in parts[qid]]
        adjust = [c["adjustment"] for c in parts[qid]]
        scores = {
            "metadata": meta,
            "metadata_adjusted": [m + a for m, a in zip(meta, adjust, strict=True)],
        }
        for name, preds in heads.items():
            semantic = preds[qid]
            scores[name] = semantic
            scores["rank_" + name] = fuse(meta, semantic)
            raw = [m + 0.35 * s for m, s in zip(meta, semantic, strict=True)]
            scores["raw_" + name] = raw
            scores["adjusted_" + name] = [
                x + p for x, p in zip(raw, adjust, strict=True)
            ]
        for label, values in scores.items():
            order = rank(row["ids"], values)
            outcomes.setdefault(label, []).append(
                metrics(order, votes[row["seed"]], family)
            )
    fields = ("ndcg@10", "recall@10")
    means = {
        name: {k: fmean(v[k] for v in vals) for k in fields}
        for name, vals in outcomes.items()
    }
    pairs = {}
    comparisons = {
        "rank_jina": ["rank_minilm", "metadata"],
        "rank_minilm": ["metadata"],
        "raw_jina": ["raw_minilm"],
        "adjusted_jina": ["adjusted_minilm", "metadata_adjusted"],
        "adjusted_minilm": ["metadata_adjusted"],
    }
    for method, bases in comparisons.items():
        for base in bases:
            pairs[method + "_minus_" + base] = {
                k: paired(
                    [v[k] for v in outcomes[method]], [v[k] for v in outcomes[base]]
                )
                for k in fields
            }
    return {"means": means, "paired": pairs}


def report(engine, control, genres, cards, rich):
    rows = freeze(ROOT, engine)
    if digest(INPUT) != SOURCE or lines(INPUT) != rows:
        raise ValueError("Fixture drift")
    details, jina, mini, full = map(read, (control, genres, cards, rich))
    qids = {r["qid"] for r in rows}
    for data, revision in (
        (details, REVISION),
        (jina, MODELS["jina35"][1]),
        (mini, REVISION),
        (full, MODELS["jina35"][1]),
    ):
        if (
            data["revision"] != revision
            or data["input"] != SOURCE
            or data["manifest"] != MANIFEST
            or set(data["scores"]) != qids
        ):
            raise ValueError("Mismatched method")
    if (
        jina["tier"] != "genres"
        or mini["tier"] != "cards"
        or full["mode"] != "forward"
        or set(details["components"]) != qids
    ):
        raise ValueError("Wrong evidence tier")
    packets = list(cases())
    if jina["evidence"] != evidence(packets, "genres") or mini["evidence"] != evidence(
        packets, "cards"
    ):
        raise ValueError("Evidence projection mismatch")
    parts = details["components"]
    for key, values in parts.items():
        if [
            x["metadata"] + x["embedding"] + x["adjustment"] for x in values
        ] != details["scores"][key]:
            raise ValueError("Wrong hybrid components")
    dense = {k: [c["embedding"] / 0.35 for c in values] for k, values in parts.items()}
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    return {
        label: compare_heads(
            rows, parts, {"minilm": a, "jina": b}, votes, engine.family
        )
        for label, a, b in (
            ("genres", dense, jina["scores"]),
            ("cards", mini["scores"], full["scores"]),
        )
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "genres", "cards", "rich"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        print(
            json.dumps(
                report(Ranker(db), args.control, args.genres, args.cards, args.rich),
                indent=2,
            )
        )
