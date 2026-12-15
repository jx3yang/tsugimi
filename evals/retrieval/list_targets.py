"""Recover both full teacher permutations for the frozen short-card pool."""

import argparse
import json
from pathlib import Path

from .distill import preferences
from .learn import digest
from .listwise import decode, orders
from .lm_student import lines, read, write


def targets(row, orientations, answers):
    ids = row["ids"]
    rankings = [
        decode(" ".join(a), order)
        for a, order in zip(answers, orientations, strict=True)
    ]
    if (
        any(sorted(order) != sorted(ids) for order in rankings)
        or [list(p) for p in preferences(*rankings)] != row["pairs"]
    ):
        raise ValueError("Ballots disagree with accepted teacher labels")
    return [[ids.index(i) for i in order] for order in rankings]


def build(root, out):
    point = root / "scale-point-v1"
    export = root / "teacher-export-v6"
    archive = root / "distill-scale"
    queue = root / "teacher-queue-v1"
    meta = read(export / "data.json")
    m = read(point / "manifest.json")
    if (
        digest(point / "train.jsonl") != m["train"]["sha256"]
        or digest(export / "requests.jsonl") != m["teacher"]
        or m["teacher"] != meta["requests.jsonl"]
    ):
        raise ValueError("Training source changed")
    for folder, files in (
        (archive, meta["teacher_files"]),
        (queue, meta["teacher_queue"]["files"]),
    ):
        for name, expected in files.items():
            if digest(folder / name) != expected:
                raise ValueError("Teacher archive drift")
    sides = ["left", "right"]
    prior = [read(archive / f"{s}.json") for s in sides]
    ballots: dict = {}
    for r in read(archive / "manifest.json")["slates"]:
        ballots[r["query"]] = (
            orders(r["ids"], r["seed"]),
            [a[r["qid"]] for a in prior],
        )
    for name in sorted(meta["teacher_queue"]["files"]):
        if name.startswith("left/") and name.endswith(".jsonl"):
            pair = [
                read(queue / s / Path(name).with_suffix(".json").name) for s in sides
            ]
            for item in lines(queue / name):
                qid = item["qid"]
                ballots[item["query"]] = (int(qid[1:]), [a[qid] for a in pair])
    requests = {r["query"]: r for r in lines(export / "requests.jsonl")}
    rows = []
    for example in lines(point / "train.jsonl"):
        q = example["query"]
        r = requests[q]
        if r["ids"] != example["ids"] or r["references"] != example["reference_ids"]:
            raise ValueError("Changed candidates")
        order, answers = ballots[q]
        if isinstance(order, int):
            order = orders(sorted(r["ids"]), order)
        rows.append(
            {
                "query": q,
                "cards": example["cards"],
                "targets": targets(r, order, answers),
            }
        )
    if (
        len(rows) < 10000
        or len(rows) != len(requests)
        or len({r["query"] for r in rows}) != len(rows)
    ):
        raise ValueError("Incomplete training split")
    out.mkdir(mode=0o700)
    write(out / "train.jsonl", rows)
    info = {
        "queries": len(rows),
        "teacher": digest(export / "data.json"),
        "source": digest(point / "manifest.json"),
        "train": digest(out / "train.jsonl"),
    }
    (out / "manifest.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    build(Path(".tsugimi"), p.parse_args().out)
