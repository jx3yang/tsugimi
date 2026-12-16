"""Validate a fresh teacher shard against an independent replay of its inputs."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .learn import digest
from .matched import canonical
from .matched_pilot import MODEL, PROTOCOL
from .matched_teacher import decide


def bind(folder, sessions, hashes):
    """Call only with session IDs and file hashes from external spawn records."""
    if (
        set(sessions) not in (set("ab"), set("abc"))
        or sessions.keys() != hashes.keys()
        or any(
            not isinstance(v, str) or not v or v.strip() != v for v in sessions.values()
        )
        or len(set(sessions.values())) != len(sessions)
    ):
        raise ValueError("Expected two independent sessions plus optional adjudication")
    answers = {}
    for view, expected in hashes.items():
        path = folder / f"{view}.answers"
        if digest(path) != expected:
            raise ValueError("Teacher output differs from receipt")
        answers[view] = json.loads(path.read_text())
    return answers


def labels(views, answers):
    rows = []
    conflicts = []
    for i, (a, b, c) in enumerate(zip(*[views[k] for k in "abc"], strict=True)):
        key = str(i)
        first = (a, answers["a"][key])
        second = (b, answers["b"][key])
        result = decide(first, second)
        if result["status"] == "needs_adjudication":
            conflicts.append(key)
            if "c" in answers:
                result = decide(first, second, (c, answers["c"][key]))
        rows.append({"texts": [a, b], **result})
    if (
        not rows
        or len(rows) % 4
        or any(
            set(v) != set(conflicts if k == "c" else map(str, range(len(rows))))
            for k, v in answers.items()
        )
    ):
        raise ValueError("Unexpected or missing ballots")
    return rows, conflicts


def collect(root, data, pools, folder):
    from .matched_shard import build

    meta = json.loads((folder / "manifest.json").read_text())
    receipt = json.loads((folder / "receipt.json").read_text())
    if (
        receipt["model"] != MODEL
        or receipt["protocol"] != PROTOCOL
        or receipt["manifest"] != digest(folder / "manifest.json")
    ):
        raise ValueError("Invalid receipt")
    with TemporaryDirectory() as tmp:
        replay = Path(tmp) / "replay"
        build(root, data, pools, replay, meta["offset"], meta["count"])
        for filename in ("manifest.json", "a.jsonl", "b.jsonl", "c.jsonl"):
            if digest(folder / filename) != digest(replay / filename):
                raise ValueError("Failed input replay")
    views = {v: (folder / f"{v}.jsonl").read_text().splitlines() for v in "abc"}
    return labels(views, bind(folder, receipt["sessions"], receipt["answers"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "pools", "folder"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    rows, conflicts = collect(Path(".tsugimi"), args.data, args.pools, args.folder)
    print(
        canonical({"status": Counter(r["status"] for r in rows), "disputes": conflicts})
    )
