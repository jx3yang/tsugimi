"""Replay tuned fusion from out-of-fold exports and compare against the frozen control."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from importlib import import_module

from tsugimi.recommend import Ranker

from .swarm_audit_cache import CACHE, load_state, project
from .swarm_audit_cf import OUT, features, measure, paired
from .swarm_audit_data import ROOT, labels, read
from .swarm_audit_joint import JOINT, OMIT, normalize

TUNED = ROOT / "cf-tuned-v1"


def inputs(engine, rows, semantic):
    torch = import_module("torch")
    np = import_module("numpy")
    valid = torch.tensor(
        [
            [bool(engine.works[i]["description"].strip()) for i in row["ids"]]
            for row in rows
        ]
    )
    assert semantic.shape == valid.shape and valid.any(1).all()
    assert torch.isfinite(semantic).all() and semantic.abs().max() <= 1.00001
    torch.testing.assert_close(
        semantic[~valid],
        (semantic.masked_fill(~valid, 0).sum(1) / valid.sum(1))[:, None].expand_as(
            semantic
        )[~valid],
        atol=1e-6,
        rtol=0,
    )
    idx = {
        i: j for j, i in enumerate(json.loads((OUT / "graph.json").read_text())["ids"])
    }
    counts = np.load(OUT / "counts.npy", mmap_mode="r")
    x = torch.tensor(features(engine.works, rows, counts, idx, False))
    return torch.cat(
        (
            x,
            semantic.masked_fill(~valid, 0).unsqueeze(2),
            (~valid).float().unsqueeze(2),
        ),
        dim=2,
    )


def semantic_scores(rows, dev):
    torch = import_module("torch")
    release = json.loads((ROOT / "jina-plot-v1.json").read_text())
    fit = CACHE / "fit"
    saved = json.loads((fit / "predictions.json").read_text())
    assert (
        saved["manifest"]
        == hashlib.sha256(
            (ROOT / "supervision-v1/report.json").read_bytes()
        ).hexdigest()
    )
    assert set(saved["oof"]) == {r["qid"] for r in rows}
    assert saved["dev"] == [r["qid"] for r in dev]
    assert saved["epochs"] == 1 + saved["curve"].index(max(saved["curve"]))
    train = torch.tensor([saved["oof"][r["qid"]] for r in rows])
    predictions = []
    for seed in (17, 29, 43):
        ckpt = torch.load(
            fit / f"projector-{seed}.pt", map_location="cuda", weights_only=True
        )
        weights = [ckpt[f"{i}.weight"].bfloat16() for i in (0, 2)]
        scores = []
        for r in dev:
            valid = torch.tensor(
                [v is not None for v in release["scores"][r["qid"]]], device="cuda"
            )
            scores.append(project(load_state(r, release), weights, valid))
        replay = torch.stack(scores).cpu()
        expected = torch.tensor(saved["seeds"][str(seed)])
        torch.testing.assert_close(replay, expected, atol=1e-6, rtol=0)
        predictions.append(expected)
    return train, torch.stack(predictions).mean(0)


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
    train_scores, dev_scores = semantic_scores(rows, dev)
    raw = inputs(engine, rows, train_scores)
    query = inputs(engine, dev, dev_scores)
    for matrix in (raw, query):
        print(
            "rows",
            len(matrix),
            "missing",
            matrix[:, :, 7].sum().item(),
            "first",
            matrix[0, 0].tolist(),
        )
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
    saved = json.loads((TUNED / "scores.json").read_text())
    control = json.loads((JOINT / "scores.json").read_text())
    for field in ("rows", "train", "graph"):
        assert saved[field] == control[field]
    assert saved["scores"]["audience"] == control["scores"]["audience"]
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
            path = TUNED / f"{arm}-{seed}.pt"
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
    for arm, preds in list(saved["scores"].items()) + [
        ("frozen_" + a, control["scores"][a]) for a in ("jina", "combined")
    ]:
        result = []
        for r, s in zip(dev, preds, strict=True):
            pairs = sorted(zip(s, r["ids"], strict=True), key=lambda p: (-p[0], p[1]))
            result.append(
                measure([i for _, i in pairs], truth[r["seed"]], engine.family)
            )
        scores[arm] = np.array(result)
        print(arm, scores[arm].mean(axis=0))
    for left, arm in (
        ("combined", "audience"),
        ("combined", "frozen_combined"),
        ("jina", "frozen_jina"),
    ):
        print(left, "minus", arm)
        assert np.array_equal(scores[left][:, 2], scores[arm][:, 2])
        for diff in (scores[left] - scores[arm]).T[:2]:
            paired(diff.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "final"))
    audit(parser.parse_args().mode)
