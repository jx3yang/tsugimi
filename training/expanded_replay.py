"""Post-hoc development replay. Change only the candidate pool before frozen fusion."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean

from evals.retrieval import expansion
from evals.retrieval.ceiling import metrics
from evals.retrieval.colikes import load as audience
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank
from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines, read
from evals.retrieval.matched import fingerprint
from tsugimi.channels import SemanticChannel
from tsugimi.recommend import Ranker
from tsugimi.vectors import load

from .assets import digest
from .experiment import BUNDLE, live, predict
from .ranker_assets import MODELS

POOL = "463de0394979b6ab0467133a1d50e62e1158a5896482c0d8a3fa0eb3e726b3d9"


def evidence(engine, row):
    q, *docs = [
        engine.works[i]["description"].strip() for i in [row["seed"], *row["ids"]]
    ]
    return fingerprint(json.dumps([q, docs]))


def check_scores(engine, row, values, *, size=100):
    if (
        len(values) != size
        or len(row["ids"]) != size
        or any(
            (v is None) == bool(engine.works[i]["description"].strip())
            or (v is not None and not -1.00001 <= v <= 1.00001)
            for i, v in zip(row["ids"], values, strict=True)
        )
    ):
        raise ValueError("Invalid plot score or missing-value alignment")


def compare(rows, votes, family):
    report = {}
    for method in ("baseline", "expanded"):
        rankings = [rank(r[method]["ids"], r[method]["logits"]) for r in rows]
        scores = [
            metrics(order, votes[row["seed"]], family)
            for order, row in zip(rankings, rows, strict=True)
        ]
        report[method] = {
            k: [s[k] for s in scores] for k in ("ndcg@10", "recall@10", "recall@100")
        }
        report[method]["distinct_top10"] = len(
            {family[i] for order in rankings for i in order[:10]}
        )
    return {
        "queries": len(rows),
        "distinct_top10": {m: d["distinct_top10"] for m, d in report.items()},
        "metrics": {
            k: {
                "baseline": fmean(report["baseline"][k]),
                "expanded": fmean(report["expanded"][k]),
                "delta": paired(report["expanded"][k], report["baseline"][k]),
            }
            for k in ("ndcg@10", "recall@10", "recall@100")
        },
    }


def run(engine, db, output):
    import torch

    pools = expansion.freeze(engine, audience(ROOT / "colikes.npz", db), INPUT)
    if fingerprint(json.dumps(pools)) != POOL:
        raise ValueError("Changed ordered pools")
    rows = lines(INPUT)
    cache = read(ROOT / "jina-plot-v1.json")
    ref = read(BUNDLE / "scores.json")
    if (
        cache["input"] != SOURCE
        or cache["catalog"] != expansion.CATALOG
        or cache["revision"] != MODELS["jina35"][1]
        or cache["tier"] != "synopsis"
        or ref["qids"] != [r["qid"] for r in rows]
    ):
        raise ValueError("Baseline metadata mismatch")
    plots = cache["scores"]
    for r in rows:
        if cache["evidence"][r["qid"]] != evidence(engine, r):
            raise ValueError("Changed synopsis evidence")
        check_scores(engine, r, plots[r["qid"]])
    before = predict(engine, rows, plots)
    torch.testing.assert_close(
        torch.tensor(before),
        torch.tensor(ref["scores"]["mlp_plot"]),
        atol=1e-5,
        rtol=1e-5,
    )
    probe = live(engine, rows[:1])[rows[0]["qid"]]
    check_scores(engine, rows[0], probe)
    if any(
        v is not None and abs(v - w) > 1e-5
        for v, w in zip(probe, plots[rows[0]["qid"]], strict=True)
    ):
        raise ValueError("Native baseline mismatch")
    print("Baseline scores and native parity verified", flush=True)
    expanded = [{**r, "ids": list(p[2])} for r, p in zip(rows, pools, strict=True)]
    changed = [r for r, p in zip(expanded, pools, strict=True) if p[1] != p[2]]
    if len(changed) != 95:
        raise ValueError("Unexpected number of changed pools")
    fresh = live(engine, changed)
    if set(fresh) != {r["qid"] for r in changed}:
        raise ValueError("Missing reranker outputs")
    after_plots = {**plots, **fresh}
    after = predict(engine, expanded, after_plots)
    records = []
    for r, x, b, a in zip(rows, expanded, before, after, strict=True):
        key = r["qid"]
        check_scores(engine, x, after_plots[key])
        if r["ids"] == x["ids"] and a != b:
            raise ValueError("Unchanged pool prediction drift")
        records.append(
            {
                "qid": key,
                "seed": r["seed"],
                "baseline": {"ids": r["ids"], "logits": b},
                "expanded": {
                    "ids": x["ids"],
                    "logits": a,
                    "plots": after_plots[key],
                    "evidence": evidence(engine, x),
                },
            }
        )
    with output.open("x") as f:
        json.dump(
            {"pool_sha256": POOL, "revision": cache["revision"], "rows": records},
            f,
            allow_nan=False,
        )
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    print(json.dumps(compare(records, votes, engine.family), indent=2, allow_nan=False))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new private output path")
    db = ROOT / "research.sqlite"
    vectors = ROOT / "vectors.npz"
    for path, expected in [
        (db, expansion.CATALOG),
        (vectors, expansion.VECTORS),
        (INPUT, SOURCE),
        (ROOT / "colikes.npz", expansion.AUDIENCE),
        (ROOT / "jina-plot-v1.json", read(BUNDLE / "report.json")["features"]),
    ]:
        if digest(path) != expected:
            raise ValueError(f"Unverified asset {path.name}")
    torch.set_num_threads(2)
    with (
        closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn,
        torch.inference_mode(),
    ):
        engine = Ranker(
            conn, method="hybrid", channel=SemanticChannel(*load(vectors, db), None, {})
        )
        run(engine, db, args.output)


if __name__ == "__main__":
    main()
