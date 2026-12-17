"""Reproject marker states with raw checkpoint tensors and score a complete fit."""

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from importlib import import_module
from pathlib import Path
from statistics import fmean

from tsugimi.recommend import Ranker

from .swarm_audit_cf import measure, paired
from .swarm_audit_data import ROOT, labels, read

CACHE = ROOT / "projector-v1"


def load_state(row, release):
    torch = import_module("torch")
    body = [
        release["revision"],
        release["catalog"],
        "bf16-jina_window-v1",
        row["seed"],
        row["ids"],
    ]
    key = hashlib.sha256(json.dumps(body).encode()).hexdigest()
    path = CACHE / (key + ".pt")
    if not path.with_suffix(".sha256").exists():
        return None
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == path.with_suffix(".sha256").read_text()
    )
    record = torch.load(path, map_location="cpu", weights_only=True)
    x = record["states"].cuda()
    assert x.shape == (101, 1024) and record["key"] == key and x.dtype == torch.bfloat16
    return x


def project(x, weights, valid):
    a, b = weights

    # Native Jina projects the query separately. Combining markers changes
    # CUDA BF16 rounding and failed the original tolerance on a real pool.
    def head(markers):
        return (((markers @ a.T).relu()) @ b.T).float()

    p = import_module("torch").cat([head(x[:1]), head(x[1:])])
    z = p / p.norm(dim=1, keepdim=True)
    y = z[1:] @ z[0]
    y[~valid] = y[valid].mean()
    return y


def scores(dev, predictions):
    torch = import_module("torch")
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        engine = Ranker(db)
    truth = labels(engine, {r["seed"] for r in dev})
    seeds = torch.tensor([predictions["seeds"][s] for s in ("17", "29", "43")])
    metrics = []
    for name, values in (
        ("release", predictions["release"]),
        ("tuned", seeds.mean(0).tolist()),
    ):
        data = []
        for r, s in zip(dev, values, strict=True):
            order = sorted(zip(s, r["ids"], strict=True), key=lambda p: (-p[0], p[1]))
            data.append(measure([i for _, i in order], truth[r["seed"]], engine.family))
        print(name, [fmean(v) for v in zip(*data, strict=True)])
        metrics.append(data)
    for j in range(2):
        paired([b[j] - a[j] for a, b in zip(*metrics, strict=True)])
    assert all(a[2] == b[2] for a, b in zip(*metrics, strict=True))


def check(final):
    torch = import_module("torch")
    safe_open = import_module("safetensors").safe_open
    release = json.loads((ROOT / "jina-plot-v1.json").read_text())
    with safe_open(Path(".cache/jina35/model.safetensors"), framework="pt") as f:
        original = [f.get_tensor(f"projector.{i}.weight").cuda() for i in (0, 2)]
    dev = read("deep-scale-v1/inputs.jsonl")
    errors = []
    checkpoints = {"release": original}
    expected = {}
    predictions = {}
    if final:
        dest = CACHE / "fit"
        predictions = json.loads((dest / "predictions.json").read_text())
        assert predictions["dev"] == [r["qid"] for r in dev]
        assert (
            predictions["manifest"]
            == hashlib.sha256(
                (ROOT / "supervision-v1/report.json").read_bytes()
            ).hexdigest()
        )
        assert (
            predictions["epochs"]
            == predictions["curve"].index(max(predictions["curve"])) + 1
        )
        assert set(predictions["oof"]) == {
            r["qid"] for r in read("supervision-v1/train.jsonl")
        }
        assert all(
            len(v) == 100 and all(map(math.isfinite, v))
            for v in predictions["oof"].values()
        )
        expected = {"release": predictions["release"], **predictions["seeds"]}
        assert set(expected) == {"release", "17", "29", "43"}
        for seed in predictions["seeds"]:
            d = torch.load(
                dest / f"projector-{seed}.pt", weights_only=True, map_location="cuda"
            )
            assert set(d) == {"0.weight", "2.weight"}
            checkpoints[seed] = [d[f"{i}.weight"].bfloat16() for i in (0, 2)]
    for n, r in enumerate(dev):
        x = load_state(r, release)
        if x is None:
            assert not final, "Incomplete development cache"
            continue
        ref = release["scores"][r["qid"]]
        valid = torch.tensor([s is not None for s in ref], device="cuda")
        for name, weights in checkpoints.items():
            p = project(x, weights, valid)
            if name == "release":
                usable = [i for i, s in enumerate(ref) if s is not None]
                values = p.tolist()
                errors.append(max(abs(values[i] - ref[i]) for i in usable))
                assert (
                    sorted(usable, key=lambda i: (-values[i], r["ids"][i]))[:10]
                    == sorted(usable, key=lambda i: (-ref[i], r["ids"][i]))[:10]
                )
            if final:
                torch.testing.assert_close(
                    p.cpu(), torch.tensor(expected[name][n]), rtol=0, atol=1e-6
                )
    print("dev replay", len(errors), "max error", max(errors))
    assert max(errors) < 0.0001
    if final:
        scores(dev, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final",
        action="store_true",
        help="Require every development context and replay tuned models",
    )
    check(parser.parse_args().final)
