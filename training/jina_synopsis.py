"""Release Jina on the 119 development pools with only synopsis text."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines
from evals.retrieval.matched import fingerprint

from .assets import digest
from .plot_features import CATALOG, POOLS, TRAIN, dataset
from .semantic_heads import jina


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--train",
        action="store_true",
        help="Score eligible training pools only, without fitting",
    )
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    db = ROOT / "research.sqlite"
    if digest(db) != CATALOG or digest(INPUT) != SOURCE:
        raise ValueError("Unexpected data")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        plots = {
            i: json.loads(body)["description"].strip()
            for i, body in con.execute("SELECT id,body FROM works")
        }
    pools = dataset()[1] if args.train else lines(INPUT)
    rows = [(r["qid"], plots[r["seed"]], [plots[i] for i in r["ids"]]) for r in pools]
    if not all(q for _, q, _ in rows):
        raise ValueError("Missing reference synopsis")
    result = jina(rows)
    for key, _, items in rows:
        result["scores"][key] = [
            v if text else None
            for v, text in zip(result["scores"][key], items, strict=True)
        ]
    result.update(
        input=SOURCE,
        catalog=CATALOG,
        code=digest(Path(__file__)),
        tier="synopsis",
        split="train" if args.train else "development",
        train=TRAIN,
        pools=POOLS,
        evidence={key: fingerprint(json.dumps([q, items])) for key, q, items in rows},
    )
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
