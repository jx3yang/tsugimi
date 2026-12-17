"""Verify the three-way metadata, audience and frozen semantic comparison."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from importlib import import_module
from pathlib import Path

from tsugimi.recommend import Ranker

from .swarm_audit_cache import load_state, project
from .swarm_audit_cf import OUT, features, measure, paired
from .swarm_audit_data import ROOT, labels, read

JOINT = ROOT / "cf-jina-v1"
OMIT = {"audience": slice(6, 8), "jina": slice(3, 6), "combined": slice(8, 8)}


def inputs(engine, rows):
    torch = import_module("torch")
    np = import_module("numpy")
    release = json.loads((ROOT / "jina-plot-v1.json").read_text())
    idx = {
        i: j for j, i in enumerate(json.loads((OUT / "graph.json").read_text())["ids"])
    }
    counts = np.load(OUT / "counts.npy", mmap_mode="r")
    x = torch.tensor(features(engine.works, rows, counts, idx, False))
    with import_module("safetensors").safe_open(
        Path(".cache/jina35/model.safetensors"), framework="pt"
    ) as f:
        weights = [f.get_tensor(f"projector.{i}.weight").cuda() for i in (0, 2)]
    semantic = []
    for row in rows:
        h = load_state(row, release)
        if h is None:
            raise ValueError("Missing full-list marker cache")
        valid = torch.tensor(
            [bool(engine.works[i]["description"].strip()) for i in row["ids"]],
            device="cuda",
        )
        y = project(h, weights, valid)
        if row["qid"] in release["scores"]:
            ref = release["scores"][row["qid"]]
            assert valid.tolist() == [value is not None for value in ref]
            torch.testing.assert_close(
                y[valid].cpu(),
                torch.tensor([v for v in ref if v is not None]),
                rtol=0,
                atol=0.0001,
            )
        semantic.append(
            torch.stack([y.masked_fill(~valid, 0), (~valid).float()], dim=1).cpu()
        )
    result = torch.cat([x, torch.stack(semantic)], dim=2)
    print(
        "rows",
        len(rows),
        "missing",
        int(result[:, :, 7].sum()),
        "first",
        result[0, 0].tolist(),
        flush=True,
    )
    return result


def normalize(train, query):
    def impute(x):
        x = x.clone()
        for flag, cols in ((5, slice(3, 5)), (7, slice(6, 7))):
            valid = train[:, :, flag] == 0
            x[:, :, cols][x[:, :, flag] > 0] = train[valid][:, cols].mean(0)
        return x

    # Recompute scaling directly over imputed observations.
    matrix = impute(train)
    mu = matrix.double().mean((0, 1)).float()
    sd = matrix.double().std((0, 1), unbiased=False).float().clamp_min(1e-6)
    return (matrix - mu) / sd, (impute(query) - mu) / sd, mu, sd


def audit(mode):
    torch = import_module("torch")
    np = import_module("numpy")
    torch.set_num_threads(1)
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        engine = Ranker(db)
    dev = read("deep-scale-v1/inputs.jsonl")
    rows = read("supervision-v1/train.jsonl")
    assert len(rows) == 632 and len(dev) == 119
    limit = 2 if mode == "sample" else None
    raw = inputs(engine, rows[:limit])
    query = inputs(engine, dev[:limit])
    train, x, mu, sd = normalize(raw, query)
    target = torch.tensor([r["gains"] for r in rows[:2]])
    torch.manual_seed(17)
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1, bias=False)
    )
    for arm, skip in OMIT.items():
        z = train[:2].clone()
        z[:, :, skip] = 0
        model.zero_grad()
        logits = model(z).squeeze(-1)
        loss = (logits.logsumexp(1) - (target * logits).sum(1) / target.sum(1)).mean()
        loss.backward()
        assert not model[0].weight.grad[:, skip].any()
        print(arm, "probe loss", loss.item())
    if mode != "final":
        print("Inputs only, no result verified")
        return
    saved = json.loads((JOINT / "scores.json").read_text())
    assert saved["rows"] == [{k: r[k] for k in ("qid", "seed", "ids")} for r in dev]
    assert (
        saved["train"]
        == hashlib.sha256(
            (ROOT / "supervision-v1/train.jsonl").read_bytes()
        ).hexdigest()
    )
    for arm, skip in OMIT.items():
        z = x.clone()
        z[:, :, skip] = 0
        preds = []
        for seed in (17, 29, 43):
            path = JOINT / f"{arm}-{seed}.pt"
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == saved["weights"][path.name]
            )
            ckpt = torch.load(path, weights_only=True, map_location="cpu")
            assert ckpt["arm"] == arm
            torch.testing.assert_close(mu, ckpt["mu"], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(sd, ckpt["sd"], atol=1e-6, rtol=1e-6)
            w = ckpt["state"]
            preds.append(
                ((z @ w["0.weight"].T + w["0.bias"]).relu() @ w["2.weight"].T).squeeze(
                    -1
                )
            )
        torch.testing.assert_close(
            torch.stack(preds).mean(0),
            torch.tensor(saved["scores"][arm]),
            atol=1e-5,
            rtol=1e-5,
        )
    truth = labels(engine, {r["seed"] for r in dev})
    scores = {}
    for arm in OMIT:
        result = []
        for r, s in zip(dev, saved["scores"][arm], strict=True):
            pairs = sorted(zip(s, r["ids"], strict=True), key=lambda p: (-p[0], p[1]))
            result.append(
                measure([i for _, i in pairs], truth[r["seed"]], engine.family)
            )
        scores[arm] = np.array(result)
        print(arm, scores[arm].mean(axis=0))
    for arm in ("audience", "jina"):
        print("combined minus", arm)
        for diff in (scores["combined"] - scores[arm]).T[:2]:
            paired(diff.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sample", "check", "final"))
    audit(parser.parse_args().mode)
