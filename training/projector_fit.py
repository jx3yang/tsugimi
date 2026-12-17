"""Fit a listwise projector on cached CUDA marker states and export held predictions."""

import argparse
import copy
import json
from math import log2
from statistics import fmean

import torch
from safetensors import safe_open
from torch import nn

from evals.retrieval.jina_ablation import rank
from evals.retrieval.lm_student import read

from .assets import digest
from .fusion import SEEDS
from .projector import cosine, train
from .projector_cache import CACHE, OUT, get, parity, reference
from .ranker_assets import verify
from .supervision import OUT as DATA
from .supervision import load


def release():
    head = nn.Sequential(
        nn.Linear(1024, 512, bias=False), nn.ReLU(), nn.Linear(512, 512, bias=False)
    )
    with safe_open(verify("jina35") / "model.safetensors", framework="pt") as f:
        head.load_state_dict(
            {k: f.get_tensor("projector." + k) for k in head.state_dict()}
        )
    return head.cuda().bfloat16().requires_grad_(False)


def batch(engine, rows):
    x = torch.stack([get(r) for r in rows]).cuda()
    valid = torch.tensor(
        [
            [bool(engine.works[i]["description"].strip()) for i in r["ids"]]
            for r in rows
        ],
        device="cuda",
    )
    return x, valid


def training(engine, rows):
    x, valid = batch(engine, rows)
    return x, torch.tensor([r["gains"] for r in rows], device="cuda"), valid


@torch.no_grad()
def predict(head, x, valid):
    scores = torch.cat([cosine(head, part) for part in x.split(1)])
    if not valid.any(1).all():
        raise ValueError("No synopses")
    means = scores.masked_fill(~valid, 0).sum(1) / valid.sum(1)
    return torch.where(valid, scores, means[:, None]).cpu()


def conditional(rows, scores):
    # Fold-only selection metric. Its ideal uses supported slots within this list.
    def dcg(y):
        return sum(v / log2(j + 2) for j, v in enumerate(y[:10]))

    values = []
    for r, p in zip(rows, scores.tolist(), strict=True):
        gains = dict(zip(r["ids"], r["gains"], strict=True))
        order = rank(r["ids"], p)
        values.append(
            dcg([gains[i] for i in order]) / dcg(sorted(r["gains"], reverse=True))
        )
    return values


def probe(head, engine):
    x, y, mask = training(engine, load()[:8])
    history = []
    for adapted, loss in train(head, x, y, mask, 17, epochs=20):
        history.append(loss)
    if history[-1][0] >= history[0][0]:
        raise ValueError("No overfit")
    before = predict(adapted, x, mask)
    path = OUT / "probe.pt"
    torch.save(adapted.state_dict(), path)
    check = copy.deepcopy(head).float()
    check.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(predict(check, x, mask), before, rtol=0, atol=0)
    print("8-list CE", history[0][0], history[-1][0], "KL", history[-1][1], flush=True)


def folds(head, engine, base):
    results = [[] for _ in range(5)]
    outputs = [{} for _ in range(5)]
    frozen = []
    shuffled = [[] for _ in range(5)]
    matched = [[] for _ in range(5)]
    rng = torch.Generator().manual_seed(42)
    for k in range(5):
        rows = load(k)
        held = [r for r in base if r["fold"] == k]
        banned = {engine.family[r["seed"]] for r in held}
        if any(
            engine.family[i] in banned for r in rows for i in [r["seed"], *r["ids"]]
        ):
            raise ValueError("Held family present in fit")
        data = training(engine, rows)
        check = batch(engine, held)
        frozen.extend(conditional(held, predict(head, *check)))
        # One extra negative-control fit per fold. Only shuffle observed text slots.
        x, gains, mask = data
        randomized = gains.clone()
        for row, valid in zip(randomized, mask, strict=True):
            values = row[valid]
            row[valid] = values[torch.randperm(len(values), generator=rng)]
        for j, (model, _) in enumerate(train(head, x, randomized, mask, 17)):
            shuffled[j].extend(conditional(held, predict(model, *check)))
        for seed in SEEDS:
            for j, (model, _) in enumerate(train(head, *data, seed)):
                pred = predict(model, *check)
                measures = conditional(held, pred)
                results[j].extend(measures)
                if seed == 17:
                    matched[j].extend(measures)
                for r, values in zip(held, pred, strict=True):
                    outputs[j].setdefault(r["qid"], []).append(values)
        print("fold", k, "held", len(held), flush=True)
    curve = list(map(fmean, results))
    best = max(range(5), key=curve.__getitem__)
    oof = {k: torch.stack(v).mean(0).tolist() for k, v in outputs[best].items()}
    if len(oof) != len(base) or any(
        len(v) != len(SEEDS) for v in outputs[best].values()
    ):
        raise ValueError("Incomplete predictions")
    print(
        "shuffled",
        list(map(fmean, shuffled)),
        "matched",
        list(map(fmean, matched)),
        flush=True,
    )
    if fmean(shuffled[best]) >= fmean(matched[best]) and fmean(shuffled[best]) > fmean(
        frozen
    ):
        raise ValueError("Shuffled labels match or outperform the held curve")
    print("frozen", fmean(frozen), "held curve", curve, flush=True)
    return best + 1, curve, oof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probe", "fit"])
    args = parser.parse_args()
    engine, dev = reference()
    head = release()
    if args.mode == "probe":
        probe(head, engine)
        return
    dest = OUT / "fit"
    if dest.exists():
        raise FileExistsError(dest)
    base = load()
    check = batch(engine, dev)
    original = predict(head, *check)
    saved = read(CACHE)["scores"]
    for r, p in zip(dev, original.tolist(), strict=True):
        parity(r, p, saved[r["qid"]])
    epochs, curve, oof = folds(head, engine, base)
    data = training(engine, base)
    dest.mkdir()
    predictions = {}
    for seed in SEEDS:
        for model, loss in train(head, *data, seed, epochs):
            print(seed, loss, flush=True)
        path = dest / f"projector-{seed}.pt"
        torch.save(model.state_dict(), path)
        restored = copy.deepcopy(head).float()
        restored.load_state_dict(torch.load(path, weights_only=True))
        pred = predict(restored, *check)
        torch.testing.assert_close(pred, predict(model, *check), rtol=0, atol=0)
        predictions[seed] = pred.tolist()
    with (dest / "predictions.json").open("x") as f:
        json.dump(
            {
                "manifest": digest(DATA / "report.json"),
                "epochs": epochs,
                "curve": curve,
                "oof": oof,
                "dev": [r["qid"] for r in dev],
                "release": original.tolist(),
                "seeds": predictions,
            },
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
