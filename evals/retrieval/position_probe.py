"""Rotate training slots without changing a single supervised title preference."""

import argparse
import json
from pathlib import Path

from .learn import digest
from .lm_student import lines, read, write


def rotate(row: dict) -> dict:
    if len(row["cards"]) != 8:
        raise ValueError("Expected eight titles")
    return {
        **row,
        "cards": row["cards"][4:] + row["cards"][:4],
        "pairs": [[(a + 4) % 8, (b + 4) % 8] for a, b in row["pairs"]],
    }


def prepare(source: Path, out: Path) -> None:
    data = read(source / "data.json")
    if digest(source / "train.jsonl") != data["train.jsonl"]:
        raise ValueError("Training data changed")
    out.mkdir(mode=0o700)
    write(out / "train.jsonl", [rotate(r) for r in lines(source / "train.jsonl")])
    for name in (
        "eval.jsonl",
        "private.jsonl",
        "left.jsonl",
        "right.jsonl",
        "left.json",
        "right.json",
    ):
        if (source / name).exists():
            (out / name).write_bytes((source / name).read_bytes())
    data["original_train"] = data["train.jsonl"]
    data["train.jsonl"] = digest(out / "train.jsonl")
    (out / "data.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    prepare(args.source, args.out)
