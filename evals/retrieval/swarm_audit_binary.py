"""Reconstruct the unseen binary cohort, check pools, replay fusion and rescore."""

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from importlib import import_module
from pathlib import Path
from statistics import fmean

from tsugimi.intent import Intent
from tsugimi.research import Settings

from .swarm_audit_cache import CACHE, load_state, project
from .swarm_audit_cf import measure, paired
from .swarm_audit_data import ROOT, read
from .swarm_audit_joint import JOINT, inputs
from .swarm_audit_tuned import TUNED

DATA = ROOT / "binary-dev-v1"


def reconstruct(engine):
    fam = engine.family
    reserved = {fam[r["seed"]] for r in read("deep-scale-v1/inputs.jsonl")}
    train: set[int] = set()
    for part in ("validation", "test", "train"):
        exclude = train if part == "train" else reserved
        for r in read(f"matched-intents-v1/{part}.jsonl"):
            exclude.update(fam[i] for i in r["references"])
    candidates: set[int] = set()
    for p in ["train"] + [f"fit-{i}" for i in range(5)]:
        for row in read(f"supervision-v1/{p}.jsonl"):
            assert fam[row["seed"]] in train
            candidates.update(fam[i] for i in row["ids"])
    assert (len(reserved), len(train), len(candidates)) == (1719, 6400, 4591)
    blocked = reserved | train | candidates
    mapping = {w["mal_id"]: i for i, w in engine.works.items() if w.get("mal_id")}
    path = Path(".cache/recommendations-2025.csv")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "771991d60f3c4c72fb097d1da0d1a067c2a9bacc9c113b779d30a52c053357a1"
    )
    targets = defaultdict(set)
    with path.open() as fd:
        for edge in csv.DictReader(fd):
            a = mapping.get(int(edge["mal_id"]))
            b = mapping.get(int(edge["recommendation_mal_id"]))
            if (
                a
                and b
                and fam[a] not in blocked
                and fam[b] not in reserved
                and fam[a] != fam[b]
            ) and (
                engine.works[a]["kind"] == "anime"
                and engine.works[a]["description"].strip()
            ):
                targets[a].add(fam[b])
    reps: dict[int, int] = {}
    for seed in sorted(targets):
        reps.setdefault(fam[seed], seed)
    assert len(reps) == 166
    return {s: {t: 1.0 for t in targets[s]} for s in reps.values()}


def audit(mode):
    db = ROOT / "research.sqlite"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        engine = Settings("hybrid" if mode == "check" else "metadata").ranker(conn, db)
    truth = reconstruct(engine)
    print("seeds", len(truth), "targets", sum(map(len, truth.values())), flush=True)
    assert (
        hashlib.sha256((DATA / "rows.jsonl").read_bytes()).hexdigest()
        == "f67a89572bcc4376634230505637e2ddd4b7d7b3313aa31f883f564679b271d0"
    )
    rows = read("binary-dev-v1/rows.jsonl")
    assert len(rows) == len({r["qid"] for r in rows}) == len(truth)
    assert set(truth) == {r["seed"] for r in rows}
    if mode == "check":
        for r in rows:
            hits = engine._rank(Intent("similar", (r["seed"],)), "anime", 100, "")
            assert [h["id"] for h in hits] == r["ids"]
    for r in rows:
        assert r["qid"] == f"binary-{r['seed']}"
        assert len(r["ids"]) == 100
        assert len({engine.family[i] for i in [r["seed"], *r["ids"]]}) == 101
    print(
        "lists",
        len(rows),
        "missing",
        sum(not engine.works[i]["description"].strip() for r in rows for i in r["ids"]),
        flush=True,
    )
    if mode == "check":
        return
    saved = json.loads((DATA / "predictions.json").read_text())
    for r, p in zip(rows, saved, strict=True):
        assert r["seed"] == p["seed"] and r["ids"] == p["ids"]
        for name in ("frozen", "tuned", "audience"):
            assert len(p[name]) == 100 and all(map(math.isfinite, p[name]))
    replay(engine, rows, saved)
    results = {}
    for arm in ("hybrid", "frozen", "tuned", "audience"):
        data = []
        for p in saved:
            ids = p["ids"]
            if arm != "hybrid":
                ids = [
                    i
                    for score, i in sorted(
                        zip(p[arm], ids, strict=True), key=lambda x: (-x[0], x[1])
                    )
                ]
            data.append(measure(ids, truth[p["seed"]], engine.family))
        results[arm] = list(zip(*data, strict=True))
        print(arm, [fmean(col) for col in results[arm]])
        assert results[arm][2] == results["hybrid"][2]
    print("no hit", results["hybrid"][2].count(0.0))
    for i in range(2):
        diff = [
            t - f
            for t, f in zip(results["tuned"][i], results["frozen"][i], strict=True)
        ]
        print("wins/losses", sum(d > 0 for d in diff), sum(d < 0 for d in diff))
        paired(diff)


def replay(engine, rows, saved):
    torch = import_module("torch")
    torch.set_num_threads(1)
    release = json.loads((ROOT / "jina-plot-v1.json").read_text())
    frozen = inputs(engine, rows)
    tuned = frozen.clone()
    vectors = []
    for seed in (17, 29, 43):
        state = torch.load(
            CACHE / "fit" / f"projector-{seed}.pt",
            map_location="cuda",
            weights_only=True,
        )
        weights = [state[f"{i}.weight"].bfloat16() for i in (0, 2)]
        vectors.append(
            torch.stack(
                [
                    project(
                        load_state(r, release), weights, (frozen[i, :, 7] == 0).cuda()
                    )
                    for i, r in enumerate(rows)
                ]
            ).cpu()
        )
    tuned[:, :, 6] = torch.stack(vectors).mean(0).masked_fill(tuned[:, :, 7].bool(), 0)
    for name in ("audience", "frozen", "tuned"):
        dest = TUNED if name == "tuned" else JOINT
        arm = "audience" if name == "audience" else "combined"
        manifest_path = dest / "scores.json"
        expected = (
            "3783ef2773d7f81406a849c6f5407d115e2f7db0583f2b5a119f246f28be7ad4"
            if dest == TUNED
            else "5992e36d24d15dd444ce0214a085a2d5d80f48094a27d972ff02fe0aed13e8ce"
        )
        assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == expected
        manifest = json.loads(manifest_path.read_text())
        raw = tuned if name == "tuned" else frozen
        logits = []
        for seed in (17, 29, 43):
            path = dest / f"{arm}-{seed}.pt"
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == manifest["weights"][path.name]
            )
            ck = torch.load(path, weights_only=True, map_location="cpu")
            assert ck["arm"] == arm
            x = (raw - ck["mu"]) / ck["sd"]
            x[:, :, 3:5] *= 1 - raw[:, :, 5:6]
            x[:, :, 6] *= 1 - raw[:, :, 7]
            if name == "audience":
                x[:, :, 6:] = 0
            w = ck["state"]
            logits.append(
                ((x @ w["0.weight"].T + w["0.bias"]).relu() @ w["2.weight"].T).squeeze(
                    -1
                )
            )
        torch.testing.assert_close(
            torch.stack(logits).mean(0),
            torch.tensor([p[name] for p in saved]),
            atol=1e-5,
            rtol=1e-5,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "final"])
    audit(parser.parse_args().mode)
