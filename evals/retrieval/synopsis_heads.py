"""Matched synopsis-only head swap with no titles, tag text or ratings appended."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean

from training.ranker_assets import MODELS
from tsugimi.minilm import REVISION
from tsugimi.recommend import Ranker

from .deep_rerank import freeze
from .feedback import edges
from .heads import compare_heads
from .jina_snapshot import INPUT, ROOT, SOURCE
from .learn import digest
from .lm_student import lines, read
from .matched import fingerprint
from .metadata_diagnosis import similarities


def impute(values, texts):
    if len(values) != len(texts) or any(
        (x is None) != (not s) for x, s in zip(values, texts, strict=True)
    ):
        raise ValueError("Different missing synopsis slots")
    mean = fmean(x for x in values if x is not None)
    return [mean if x is None else x for x in values]


def report(engine, mini, jina, control):
    rows = freeze(ROOT, engine)
    if rows != lines(INPUT) or digest(INPUT) != SOURCE:
        raise ValueError("Wrong pools")
    m, j, c = map(read, (mini, jina, control))
    if (
        j["catalog"] != m["catalog"]
        or j["catalog"] != digest(ROOT / "research.sqlite")
        or j["tier"] != "synopsis"
        or m["encoder"] != REVISION
        or j["revision"] != MODELS["jina35"][1]
        or any(p["input"] != SOURCE for p in (m, j, c))
    ):
        raise ValueError("Different semantic release")
    heads: dict[str, dict] = {"minilm": {}, "jina": {}}
    parts = {}
    for r in rows:
        key = r["qid"]
        docs = [engine.works[i] for i in [r["seed"], *r["ids"]]]
        q, *texts = [d["description"].strip() for d in docs]
        if not q or j["evidence"][key] != fingerprint(json.dumps([q, texts])):
            raise ValueError("Wrong plot inputs")
        for method, run in (("minilm", m), ("jina", j)):
            heads[method][key] = impute(run["scores"][key], texts)
        parts[key] = [
            {"metadata": v, "adjustment": p["adjustment"]}
            for p, v in zip(
                c["components"][key], similarities(docs, genre_weight=1), strict=True
            )
        ]
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    return compare_heads(rows, parts, heads, votes, engine.family)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mini", "jina", "control"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        print(
            json.dumps(report(Ranker(db), args.mini, args.jina, args.control), indent=2)
        )
