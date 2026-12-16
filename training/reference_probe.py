"""Vary only the reference query for the original-order Jina run."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .assets import digest
from .pretrained import jina
from .ranker_assets import verify


@torch.inference_mode()
def probe(root, out):
    folder = verify("jina35")
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    path = root / "deep-scale-v1/inputs.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    db = root / "research.sqlite"
    if (
        digest(db)
        != json.loads((root / "arms-v1/teacher/data.json").read_text())["catalog"]
    ):
        raise ValueError("Changed catalog")
    variants = []
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        for mode in ["named", "anonymous"]:
            for r in rows:
                work = json.loads(
                    con.execute(
                        "SELECT body FROM works WHERE id=?", (r["seed"],)
                    ).fetchone()[0]
                )
                query = (
                    r["query"]
                    if mode == "named"
                    else "Recommend anime similar to this reference."
                )
                query += "\nReference genres: " + ", ".join(work["genres"])
                variants.append({**r, "query": query, "qid": mode + "-" + r["qid"]})
    _, scores, seconds = next(jina(folder, tok, variants, None))
    with out.open("x") as f:
        json.dump(
            {
                "input": digest(path),
                "seconds": seconds,
                "scores": {
                    mode: {r["qid"]: scores[mode + "-" + r["qid"]] for r in rows}
                    for mode in ("named", "anonymous")
                },
            },
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    probe(Path(".tsugimi"), p.parse_args().out)
