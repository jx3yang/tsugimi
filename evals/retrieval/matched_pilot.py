"""Freeze training-only quartet pilot with blind, independently permuted views."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from random import Random

from tsugimi.intent import Intent
from tsugimi.research import Settings

from .learn import digest
from .matched import TIER, canonical, fingerprint, render, sources
from .matched_cards import card
from .matched_teacher import decide

MODEL = "gpt-6.3-astra"
PROTOCOL = "matched-teacher-v1"


def quartets(qid):
    rng = Random(fingerprint("pilot-v1/" + qid))
    bands = [
        rng.sample(range(a, b), 4) for a, b in ((0, 10), (10, 30), (30, 60), (60, 100))
    ]
    for group in zip(*bands, strict=True):
        first = rng.sample(group, 4)
        second = first[2:] + first[:2]
        yield first, second, first[1:] + first[:1]


def dump(path, obj):
    with path.open("x") as f:
        f.write(canonical(obj) + "\n")


def build(root, data, out, count):
    checks, cases, _ = sources(root)
    train = data / "train.jsonl"
    report = json.loads((data / "report.json").read_text())
    if (
        digest(train) != report["train.jsonl"]
        or report["catalog"] != checks["catalog"]
        or count < 1
    ):
        raise ValueError("Invalid train snapshot")
    db = root / "research.sqlite"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        engine = Settings("metadata").ranker(con, db)
        blocked = {engine.family[s["seed"]] for s in cases}
        families = defaultdict(list)
        for i, w in engine.works.items():
            families[engine.family[i]].append(w["title"])

        def lookup(i):
            return card(
                {**engine.works[i], "observed_at": "2026-12-14"},
                families[engine.family[i]],
            )

        selected = {}
        views: dict[str, list[str]] = {v: [] for v in "abc"}
        rows = [json.loads(line) for line in train.read_text().splitlines()]
        for row in sorted(rows, key=lambda r: fingerprint(r["qid"])):
            if row["split"] != "train":
                raise ValueError("Split mismatch")
            if row["category"] != "single":
                continue
            (seed,) = row["references"]
            if engine.family[seed] in blocked:
                raise ValueError("Diagnostic leakage")
            hits = engine._rank(Intent("similar", (seed,)), "anime", 100, row["query"])
            ids = [h["id"] for h in hits]
            if len(ids) != 100:
                continue
            if len({engine.family[i] for i in [seed, *ids]}) != 101:
                raise ValueError("Family leakage")
            qid = row["qid"]
            selected[qid] = ids
            for orders in quartets(qid):
                for v, order in zip(views, orders, strict=True):
                    views[v].append(
                        render(
                            row["query"],
                            [lookup(seed)],
                            [lookup(ids[i]) for i in order],
                        )
                    )
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError("Insufficient train queries")
    out.mkdir(mode=0o700)
    for name, texts in views.items():
        with (out / f"{name}.jsonl").open("x") as f:
            f.write("\n".join(texts) + "\n")
    dump(
        out / "manifest.json",
        {
            "tier": TIER,
            "split": "train",
            "queries": selected,
            "catalog": checks["catalog"],
            "train": digest(train),
            "selector": "metadata-v1",
            "views": {v: digest(out / f"{v}.jsonl") for v in views},
            "protocol": PROTOCOL,
        },
    )


def load_views(folder, manifest):
    if (
        manifest["tier"] != TIER
        or manifest["split"] != "train"
        or manifest["selector"] != "metadata-v1"
        or not manifest["queries"]
        or any(
            len(ids) != 100 or len(set(ids)) != 100
            for ids in manifest["queries"].values()
        )
        or manifest["protocol"] != PROTOCOL
    ):
        raise ValueError("Wrong release")
    views = {}
    for v in "abc":
        path = folder / f"{v}.jsonl"
        if digest(path) != manifest["views"][v]:
            raise ValueError("Changed presentation")
        views[v] = path.read_text().splitlines()
        if len(views[v]) != 4 * len(manifest["queries"]):
            raise ValueError("Incomplete presentation")
    return views


def collect(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    views = load_views(folder, meta)
    receipt = json.loads((folder / "receipt.json").read_text())
    if (
        receipt["manifest"] != digest(folder / "manifest.json")
        or receipt["model"] != MODEL
        or receipt["protocol"] != PROTOCOL
    ):
        raise ValueError("Teacher provenance")
    sessions = receipt["sessions"]
    if (
        set(sessions) not in (set("ab"), set("abc"))
        or len(set(sessions.values())) != len(sessions)
        or not all(
            isinstance(s, str) and s.strip() == s and s for s in sessions.values()
        )
    ):
        raise ValueError("Independent sessions required")
    answers = {}
    for v in sessions:
        path = folder / f"{v}.answers"
        if digest(path) != receipt["answers"][v]:
            raise ValueError("Changed ballot")
        answers[v] = json.loads(path.read_text())
    output = []
    disputes = []
    for i, text in enumerate(views["a"]):

        def ballot(v, i=i):
            return views[v][i], answers[v][str(i)]

        a, b = ballot("a"), ballot("b")
        decision = decide(a, b)
        if decision["status"] == "needs_adjudication":
            disputes.append(str(i))
            if "c" in sessions:
                decision = decide(a, b, ballot("c"))
        output.append({"texts": [text, views["b"][i]], **decision})
    for v in sessions:
        if set(answers[v]) != set(
            disputes if v == "c" else map(str, range(len(output)))
        ):
            raise ValueError("Unexpected ballot set")
    return output, disputes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    build(Path(".tsugimi"), args.data, args.out, args.count)
