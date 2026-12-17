"""Recompute feature ablations, gradients and paired development metrics."""

import argparse
import itertools
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from importlib import import_module
from random import Random
from statistics import fmean, quantiles

from tsugimi.intent import canonical
from tsugimi.recommend import _SEQUEL, _SKIP, Ranker

from .swarm_audit_data import ROOT, labels, read

OUT = ROOT / "cf-fusion-v1"


def features(works, rows, counts, idx, control):
    def degree(item):
        return math.log1p(int(counts[idx[item], idx[item]])) if item in idx else 0.0

    result = []
    for row in rows:
        ref = row["seed"]
        cards = [works[i] for i in [ref, *row["ids"]]]
        terms = [{canonical(s) for s in w["genres"] + w["tags"]} - _SKIP for w in cards]
        freq = Counter(t for doc in terms for t in doc)
        w2 = {
            t: min(3.5, 1 + math.log((len(cards) + 1) / (1 + n))) ** 2
            for t, n in freq.items()
        }
        norms = [math.sqrt(sum(w2[t] for t in doc)) or 1 for doc in terms]
        x = []
        for j, item in enumerate(row["ids"], 1):
            c = cards[j]
            sim = 0.65 * sum(w2[t] for t in terms[0] & terms[j]) / norms[0] / norms[j]
            score = (c["metadata"].get("score") or {}).get("arithmeticMean") or 6
            quality = 0.11 * min(1, max(0, (score - 5) / 4))
            penalty = (
                -0.09
                if c["format"] in {"SPECIAL", "OVA"} or _SEQUEL.search(c["title"])
                else 0
            )
            audience = [0.0, 0.0, 1.0]
            if item in idx and ref in idx:
                a, b = idx[ref], idx[item]
                n = int(counts[a, b])
                if n >= 10:
                    audience = [
                        n
                        * n
                        / (50 + n)
                        / math.sqrt(int(counts[a, a]) * int(counts[b, b])),
                        math.log(n + 1),
                        0.0,
                    ]
            if control:
                audience = [degree(ref), degree(item), audience[2], *audience[:2]]
            x.append([sim, quality, penalty, *audience])
        result.append(x)
    return result


def measure(ordered, truth, family):
    if not truth or len({family[i] for i in ordered}) != len(ordered):
        raise ValueError("Empty judgments or repeated family")
    gains = [truth.get(family[i], 0) for i in ordered]

    def dcg(s):
        return sum(g / math.log2(j + 2) for j, g in enumerate(s[:10]))

    return (
        dcg(gains) / dcg(sorted(truth.values(), reverse=True)),
        sum(g > 0 for g in gains[:10]) / len(truth),
        sum(g > 0 for g in gains) / len(truth),
    )


def audit(control):
    dest = ROOT / "audience-control-v1" if control else OUT
    arms = (
        {"metadata": 3, "degrees": 5, "coverage": 6, "overlap": 8}
        if control
        else {"metadata": 3, "audience": 6}
    )
    dim = max(arms.values())
    continuous = slice(6, 8) if control else slice(3, 5)

    np = import_module("numpy")
    torch = import_module("torch")
    torch.set_num_threads(1)
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        engine = Ranker(db)
    idx = {
        i: j for j, i in enumerate(json.loads((OUT / "graph.json").read_text())["ids"])
    }
    counts = np.load(OUT / "counts.npy", mmap_mode="r")
    train = read("supervision-v1/train.jsonl")
    raw = torch.tensor(features(engine.works, train, counts, idx, control))
    mu = raw.mean((0, 1))
    mu[continuous] = raw[raw[:, :, 5] == 0][:, continuous].mean(0)

    def center(x):
        z = x - mu
        z[:, :, continuous] *= 1 - x[:, :, 5:6]
        return z

    sd = center(raw).square().mean((0, 1)).sqrt().clamp_min(1e-6)
    torch.manual_seed(17)
    model = torch.nn.Sequential(
        torch.nn.Linear(dim, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1, bias=False)
    )
    targets = torch.tensor([r["gains"] for r in train[:2]])
    target = targets / targets.sum(1, keepdim=True)
    for arm, width in arms.items():
        model.zero_grad()
        check = center(raw[:2]) / sd
        check[:, :, width:] = 0
        logits = model(check).squeeze(-1)
        loss = (logits.logsumexp(1) - (target * logits).sum(1)).mean()
        loss.backward()
        print(
            arm,
            "first loss",
            loss.item(),
            [p.grad.norm().item() for p in model.parameters()],
        )
        assert not model[0].weight.grad[:, width:].any()
        if arm == "audience":
            assert abs(loss.item() - 4.866641998291016) < 1e-5
    if not (dest / "scores.json").exists():
        print("Preflight only, predictions absent")
        return
    dev = read("deep-scale-v1/inputs.jsonl")
    truth = labels(engine, {r["seed"] for r in dev})
    pools = json.loads((dest / "scores.json").read_text())["pools"]
    assert set(pools) == {"hybrid", "walk"}
    graph = json.loads((ROOT / "graph-replay-v1.json").read_text())
    for pool, rows in pools.items():
        for original, entry, saved in zip(dev, rows, graph, strict=True):
            extra = saved["methods"]["penalized"]["extra"] if pool == "walk" else []
            assert entry["ids"] == original["ids"] + extra
            assert (
                original["qid"] == entry["qid"]
                and original["seed"] == entry["seed"]
                and original["ids"] == entry["ids"][:100]
            )
        x = (
            center(torch.tensor(features(engine.works, rows, counts, idx, control)))
            / sd
        )
        scores = []
        for arm, width in arms.items():
            data = x.clone()
            data[:, :, width:] = 0
            pred = []
            for seed in (17, 29, 43):
                state = torch.load(dest / f"{arm}-{seed}.pt", weights_only=True)[
                    "state"
                ]
                z = (data @ state["0.weight"].T + state["0.bias"]).relu() @ state[
                    "2.weight"
                ].T
                pred.append(z.squeeze(-1))
            logits = torch.stack(pred).mean(0)
            torch.testing.assert_close(
                logits, torch.tensor([r[arm] for r in rows]), atol=1e-5, rtol=1e-5
            )
            values = []
            for r in rows:
                pairs = sorted(
                    zip(r[arm], r["ids"], strict=True), key=lambda p: (-p[0], p[1])
                )
                values.append(
                    measure([i for _, i in pairs], truth[r["seed"]], engine.family)
                )
            scores.append(np.array(values))
            print(pool, arm, scores[-1].mean(axis=0))
        for previous, current in itertools.pairwise(scores):
            for diff in (current - previous).T[:2]:
                paired(diff.tolist())


def paired(diff):
    rng = Random(42)
    ci = quantiles(
        [fmean(rng.choices(diff, k=len(diff))) for _ in range(10000)],
        n=40,
        method="inclusive",
    )
    print("delta", fmean(diff), ci[0], ci[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    audit(parser.parse_args().control)
