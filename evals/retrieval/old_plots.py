"""Apply the synopsis intervention to the strongest earlier Qwen3 adapter."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tsugimi.recommend import Ranker

from .learn import digest
from .lm_student import assess, lines, read, write


def prompts(rows):
    for row in rows:
        cards = [
            c + [t] if t else c for c, t in zip(row["cards"], row["plots"], strict=True)
        ]
        for card_order in (cards, cards[::-1]):
            yield {
                "query": row["query"]
                + " Reference synopsis: "
                + " ".join(row["reference"]),
                "cards": card_order,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    folder = args.folder
    d = Path(".tsugimi/paired-v1")
    db = Path(".tsugimi/research.sqlite")
    prompt_path = folder / "prior.jsonl"
    rows = list(prompts(lines(folder / "eval.jsonl")))
    if not args.score:
        write(prompt_path, rows)
    else:
        path = folder / "prior.json"
        pred = read(path)
        if (
            lines(prompt_path) != rows
            or pred["eval"] != digest(prompt_path)
            or pred["checkpoint"] != digest(d / "run-teacher/run.json")
        ):
            raise ValueError("Prediction mismatch")
        # Use the same evaluation cases but validate the expanded prompt digest.
        from shutil import copyfile
        from tempfile import TemporaryDirectory

        with (
            TemporaryDirectory() as tmp,
            closing(
                sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
            ) as conn,
        ):
            temp = Path(tmp)
            meta = read(d / "teacher/data.json")
            for name in (
                "left.jsonl",
                "left.json",
                "right.jsonl",
                "right.json",
                "private.jsonl",
            ):
                copyfile(d / "teacher" / name, temp / name)
            copyfile(prompt_path, temp / "eval.jsonl")
            meta["eval.jsonl"] = digest(prompt_path)
            (temp / "data.json").write_text(json.dumps(meta))
            print(
                json.dumps(
                    assess(
                        Ranker(conn),
                        db,
                        temp,
                        path,
                        Path(".cache/ratings/anime_anime.csv"),
                    )
                )
            )
