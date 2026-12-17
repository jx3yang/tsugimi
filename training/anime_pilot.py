"""Private 24-request replay through the tuned studio engine, retaining failures."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from evals.retrieval.anime_routes import PILOT

from . import experiment as e


def replay(engine):
    for line in PILOT.read_text().splitlines():
        group = json.loads(line)
        for variant in ("query", "paraphrase", "contrast"):
            query = group[variant]
            try:
                (result,) = e.run(engine, [query], 100, False, method="tuned")
            except ValueError as exc:
                result = {"error": str(exc), "query": query}
            else:
                ids = result["ranked_ids"]["tuned"]
                if (
                    len({engine.family[i] for i in ids}) != len(ids)
                    or len(ids) != result["candidates"]
                ):
                    raise ValueError("Invalid tuned output")
            yield dict(id=group["id"], variant=variant, **result)


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    db = e.ROOT / "research.sqlite"
    if e.digest(db) != e.CATALOG:
        raise ValueError("Changed catalog")
    ids, matrix = e.load(e.ROOT / "vectors.npz", db)
    channel = e.SemanticChannel(ids, matrix, None, {})
    with (
        torch.inference_mode(),
        closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con,
        args.output.open("x") as out,
    ):
        engine = e.Ranker(con, method="hybrid", channel=channel)
        for r in replay(engine):
            print(json.dumps(r), file=out, flush=True)
            print(r["id"], r["variant"], "error" if "error" in r else "returned")


if __name__ == "__main__":
    main()
