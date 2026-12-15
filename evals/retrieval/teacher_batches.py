"""Shard Codex teacher inputs and validate complete mirrored ballot batches."""

import argparse
import json
from pathlib import Path

from .distill import validate
from .lm_student import lines, read, write

SIZE = 32


def process(root: Path, side: str, collect: bool) -> None:
    source = lines(root / f"{side}.jsonl")
    out = root / side
    out.mkdir(mode=0o700, exist_ok=True)
    answers = {}
    for start in range(0, len(source), SIZE):
        batch = source[start : start + SIZE]
        path = out / f"{start // SIZE:03}.jsonl"
        if not collect and not path.exists():
            write(path, batch)
        if lines(path) != batch:
            raise ValueError("Modified teacher inputs")
        if collect:
            answers.update(
                validate(read(path.with_suffix(".json")), {r["qid"] for r in batch})
            )
    if collect:
        if len(answers) != len(source):
            raise ValueError("Duplicate query IDs")
        target = root / f"{side}.json"
        if target.exists():
            if read(target) != answers:
                raise ValueError("Refusing to replace merged answers")
            return
        with target.open("x") as f:
            json.dump(answers, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    for side in ("left", "right"):
        process(args.root, side, args.collect)
