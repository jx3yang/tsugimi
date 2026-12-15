"""Expand only the evaluation ballots of a frozen student pool."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from tsugimi.recommend import Ranker

from .distill import packet
from .learn import digest
from .listwise import orders
from .lm_student import lines, read, write
from .teacher_audit import teachers


def expand(source: Path, extra: Path, database: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    meta = read(source / "data.json")
    if digest(database) != meta["catalog"]:
        raise ValueError("Different catalog")
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "expanded"
        stage.mkdir(mode=0o700)
        for name in ("private.jsonl", "eval.jsonl", "requests.jsonl", "train.jsonl"):
            copyfile(source / name, stage / name)
            if digest(stage / name) != meta[name]:
                raise ValueError(f"Changed {name}")
        cases = lines(stage / "private.jsonl")
        with closing(
            sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            engine = Ranker(db)
            answers = teachers(engine, source, extra, cases, False)
            for idx, side in enumerate(("left", "right")):
                prompts = [
                    packet(engine, s, orders(s["ids"], s["seed"])[idx]) for s in cases
                ]
                write(stage / f"{side}.jsonl", prompts)
                (stage / f"{side}.json").write_text(json.dumps(answers[side]))
                for ext in ("jsonl", "json"):
                    name = f"{side}.{ext}"
                    meta[name] = digest(stage / name)
        (stage / "data.json").write_text(json.dumps(meta, indent=2))
        stage.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("extra", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--database", type=Path, default=Path(".tsugimi/research.sqlite"))
    args = p.parse_args()
    expand(args.source, args.extra, args.database, args.out)
