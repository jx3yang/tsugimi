"""Recreate the pinned comparison and disjoint SID fit and index universes."""

import json
from collections import defaultdict
from copy import copy
from hashlib import sha256
from statistics import fmean

from .. import anime_titles as titles
from .. import supervision as s
from ..experiment import checked_parse
from ..query_rewrite import load_engine

HYBRID = "617bee5ae2af5026489d7f4abd2888b338807713fdb9415d7e843e5ab4748aef"


def folds(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"], row["audience"]].append(row["family"])
    assignment = {}
    for key in sorted(groups):
        for family in sorted(
            groups[key], key=lambda i: sha256(f"sid-v1:{i}".encode()).digest()
        ):
            if family in assignment:
                raise ValueError("Repeated seed family")
            assignment[family] = len(assignment) % 5
    return assignment


def scope(engine, catalog, train, validation, blocked):
    fit_ids = [i for i in catalog if engine.family[i] not in blocked]
    fit = titles.prune(train, blocked)
    for ids, rows in ((fit_ids, fit), (catalog, validation)):
        families = {engine.family[i] for i in ids}
        for r in rows:
            if (
                r["seed"] not in ids
                or engine.family[r["seed"]] != r["family"]
                or r["family"] in r["labels"]
                or not r["labels"]
                or not set(r["labels"]) <= families
            ):
                raise ValueError("Unreachable or self target")
    if {r["family"] for r in validation} - blocked:
        raise ValueError("Unprotected validation family")
    return {
        "fit_ids": fit_ids,
        "index_ids": catalog,
        "train": fit,
        "validation": validation,
    }


def prepare():
    for path, expected in s.SOURCES.items():
        if s.digest(path) != expected:
            raise ValueError(f"Source drift: {path}")
    parts = {}
    for name, expected in titles.SPLITS.items():
        path = titles.OUT / f"{name}.jsonl"
        if s.digest(path) != expected:
            raise ValueError("Title split drift")
        parts[name] = s.lines(path)
    engine = load_engine()
    train, held = parts["train"], parts["eval"]
    reserved = s.reserved(engine.family)
    outer = titles.training_ban(engine, reserved | {r["family"] for r in held})
    if sorted(outer) != json.loads((titles.OUT / "blocked.json").read_text()):
        raise ValueError("Changed family quarantine")
    catalog = sorted(
        i
        for i, w in engine.works.items()
        if engine.family[i] not in reserved and titles.eligible(w)
    )
    full = scope(engine, catalog, train, held, outer)
    if full["train"] != train:
        raise ValueError("Outer training drift")
    assignment = folds(train)
    scopes = {"outer": full}
    for fold in range(5):
        val = [r for r in train if assignment[r["family"]] == fold]
        ban = outer | titles.training_ban(engine, {r["family"] for r in val})
        scopes[f"fold-{fold}"] = scope(engine, full["fit_ids"], train, val, ban)
    return engine, scopes


def replay(engine, full):
    path = titles.OUT / "hybrid.jsonl"
    if s.digest(path) != HYBRID:
        raise ValueError("Hybrid snapshot drift")
    scoped = copy(engine)
    scoped.works = {i: engine.works[i] for i in full["index_ids"]}
    metrics = []
    ambiguous = 0
    for new, old in zip(
        titles.run(scoped, full["validation"]), s.lines(path), strict=True
    ):
        if {**new, "metrics": list(new["metrics"])} != old:
            raise ValueError("Hybrid order or score drift")
        try:
            checked_parse(engine, new["query"])
        except ValueError as exc:
            if "is ambiguous" not in str(exc):
                raise
            ambiguous += 1
        metrics.append(new["metrics"])
    return {
        "queries": len(metrics),
        "ambiguous": ambiguous,
        "misses": sum(m[2] == 0 for m in metrics),
        "ndcg10_recall10_recall100": [
            fmean(column) for column in zip(*metrics, strict=True)
        ],
    }


def fingerprint(data):
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def manifest(scopes):
    return {
        name: {
            "digest": fingerprint(group),
            "fit": len(group["fit_ids"]),
            "index": len(group["index_ids"]),
            "queries": len(group["train"]),
            "targets": sum(len(r["labels"]) for r in group["train"]),
            "validation": len(group["validation"]),
        }
        for name, group in scopes.items()
    }
