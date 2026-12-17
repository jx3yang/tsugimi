"""Verify the single-method studio capture against independently replayed research scores."""

import hashlib
import json
import sqlite3
from contextlib import closing
from importlib import import_module
from pathlib import Path

from tsugimi.channels import SemanticChannel
from tsugimi.recommend import Ranker
from tsugimi.vectors import load

from .swarm_audit_cache import CACHE, load_state, project
from .swarm_audit_data import ROOT
from .swarm_audit_tuned import TUNED, inputs

METHOD = "tuned"
SEEDS = (17, 29, 43)


class VectorsOnly:
    """A demo reference must resolve without encoding extra text."""

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        raise ValueError("Expected a catalog reference with precomputed vectors")

    encode_documents = encode_queries


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay(engine, query, k, saved, release):
    """Use the ranker for retrieval only. Rebuild all downstream logits independently."""
    torch = import_module("torch")
    result = engine.query(query, "anime", 100)
    assert result["method"] == "hybrid" and not result["unresolved"]
    (ref,) = result["references"]
    ids = [hit["id"] for hit in result["hits"]]
    assert len(ids) == 100 and len({engine.family[i] for i in [ref, *ids]}) == 101
    (index,) = [
        j
        for j, row in enumerate(saved["rows"])
        if row["seed"] == ref and row["ids"] == ids
    ]
    row = saved["rows"][index]
    states = load_state(row, release)
    assert states is not None
    valid = torch.tensor(
        [bool(engine.works[i]["description"].strip()) for i in ids], device="cuda"
    )
    semantics = []
    for seed in SEEDS:
        weight = torch.load(
            CACHE / "fit" / f"projector-{seed}.pt",
            map_location="cuda",
            weights_only=True,
        )
        semantics.append(
            project(states, [weight[f"{i}.weight"].bfloat16() for i in (0, 2)], valid)
        )
    x = inputs(engine, [row], torch.stack(semantics).mean(0, keepdim=True).cpu())
    logits = []
    for seed in SEEDS:
        path = TUNED / f"combined-{seed}.pt"
        assert digest(path) == saved["weights"][path.name]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["arm"] == "combined"
        z = (x - checkpoint["mu"]) / checkpoint["sd"]
        z[:, :, 3:5].masked_fill_(x[:, :, 5:6].bool(), 0)
        z[:, :, 6].masked_fill_(x[:, :, 7].bool(), 0)
        w = checkpoint["state"]
        logits.append(
            ((z @ w["0.weight"].T + w["0.bias"]).relu() @ w["2.weight"].T).flatten()
        )
    values = torch.stack(logits).mean(0)
    target = torch.tensor(saved["scores"]["combined"][index])
    torch.testing.assert_close(values, target, atol=1e-5, rtol=1e-5)

    def ordered(scores):
        pairs = sorted(
            zip(scores.tolist(), ids, strict=True), key=lambda p: (-p[0], p[1])
        )
        return [i for _, i in pairs[:k]]

    ranked = ordered(values)
    assert ranked == ordered(target)
    titles = [
        engine.works[i]["title"] + (" [upcoming]" if i in engine.upcoming else "")
        for i in ranked
    ]
    return {
        "query": query,
        "reference": engine.works[ref]["title"],
        "candidates": len(ids),
        "ranked_ids": ranked,
        "titles": titles,
    }


def verify(manifest, cli, expected, gif):
    assert manifest["method"] == METHOD and manifest["gif_sha256"] == digest(gif)
    assert len(expected) > 0 and len({r["query"] for r in expected}) == len(expected)
    assert 1 <= manifest["k"] <= 100
    for row, entry, record in zip(expected, cli, manifest["queries"], strict=True):
        assert entry["ranked_ids"] == {METHOD: row["ranked_ids"]}
        assert len(row["ranked_ids"]) == manifest["k"]
        assert entry[METHOD] == row["titles"]
        for key in ("query", "reference", "candidates"):
            assert row[key] == entry[key]
        assert record == row


def audit():
    manifest = json.loads(Path("docs/demo.json").read_text())
    cli = json.loads((ROOT / "demo-cli.json").read_text())
    capture = import_module("scripts.demo_capture")
    assert manifest["source_sha256"] == capture.fingerprint()
    assert [r["query"] for r in cli] == list(capture.QUERIES)
    assert manifest["k"] == capture.K and manifest["method"] == capture.METHOD
    assert digest(TUNED / "scores.json") == manifest["model_sha256"]
    saved = json.loads((TUNED / "scores.json").read_text())
    release = json.loads((ROOT / "jina-plot-v1.json").read_text())
    db = ROOT / "research.sqlite"
    assert digest(db) == release["catalog"]
    ids, matrix = load(ROOT / "vectors.npz", db)
    channel = SemanticChannel(ids, matrix, VectorsOnly(), {})
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        engine = Ranker(con, method="hybrid", channel=channel)
        expected = [
            replay(engine, row["query"], manifest["k"], saved, release) for row in cli
        ]
    verify(manifest, cli, expected, Path("docs/tsugimi-demo.gif"))
    print(
        "Verified demo queries, ordered slates, scores and displayed titles",
        len(expected),
    )


if __name__ == "__main__":
    audit()
