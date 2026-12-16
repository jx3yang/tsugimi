"""Offline listwise score fusion over frozen metadata and synopsis-only features."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import torch
from torch import nn

from evals.retrieval.ceiling import metrics
from evals.retrieval.compare_students import paired
from evals.retrieval.jina_ablation import rank
from evals.retrieval.jina_snapshot import SOURCE
from evals.retrieval.matched import fingerprint
from evals.retrieval.metadata_diagnosis import similarities
from tsugimi.minilm import REVISION
from tsugimi.recommend import _prior

from .assets import digest
from .plot_features import CATALOG, POOLS, TRAIN, dataset
from .ranker_assets import MODELS

FEATURES = ("metadata", "rating_bonus", "entry_penalty", "synopsis", "missing")
SEEDS = (17, 29, 43)


def features(engine, row, plots):
    docs = [engine.works[i] for i in [row["seed"], *row["ids"]]]
    if "discovery" in row:
        from .discovery import coverage

        requested = row["discovery"]["metadata"]
        meta = [0.65 * coverage(engine.features[i], requested) for i in row["ids"]]
    else:
        meta = similarities(docs, genre_weight=1)
    result = []
    for m, work, cos in zip(meta, docs[1:], plots, strict=True):
        score = (work["metadata"].get("score") or {}).get("arithmeticMean") or 6
        bonus = 0.11 * min(1, max(0, (score - 5) / 4))
        if (cos is None) != (not work["description"].strip()) or (
            cos is not None and not -1.00001 <= cos <= 1.00001
        ):
            raise ValueError("Bad synopsis coverage")
        result.append(
            [m, bonus, round(_prior(work) - bonus, 6), cos or 0.0, float(cos is None)]
        )
    return result


def targets(rows, family, votes, held):
    labels = []
    active = []
    for row in rows:
        if family[row["seed"]] in held:
            raise ValueError("Diagnostic target in fit")
        gains = {}
        for key, n in votes[row["seed"]].items():
            f = family[key]
            if n >= 3 and f not in held:
                gains[f] = max(gains.get(f, 0.0), math.log2(1 + n))
        labels.append([gains.get(family[i], 0.0) for i in row["ids"]])
        active.append([family[i] not in held for i in row["ids"]])
    y = torch.tensor(labels)
    if not (y.sum(1) > 0).all():
        raise ValueError("No usable signal")
    return y / y.sum(1, keepdim=True), torch.tensor(active)


def model_for(dim, kind):
    if kind == "linear":
        return nn.Linear(dim, 1, bias=False)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(dim, 8), nn.ReLU(), nn.Linear(8, 1, bias=False))
    raise ValueError("Unknown head")


def loss(pred, y, mask):
    logp = pred.masked_fill(~mask, -torch.inf).log_softmax(1)
    return -(y * logp.masked_fill(~mask, 0)).sum(1).mean()


def fit(train, y, mask, kind, seed):
    torch.manual_seed(seed)
    model = model_for(train.shape[-1], kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    # Fixed budget and no tuning on evaluation queries.
    history = []
    for epoch in range(40):
        for indices in torch.randperm(len(train)).split(64):
            optimizer.zero_grad()
            value = loss(model(train[indices]).squeeze(-1), y[indices], mask[indices])
            value.backward()
            optimizer.step()
        if epoch in (0, 39):
            with torch.no_grad():
                history.append(float(loss(model(train).squeeze(-1), y, mask)))
    if not all(map(math.isfinite, history)):
        raise ValueError("Nonfinite training loss")
    return model.eval(), history


def normalize(raw, mask):
    train = raw[: len(mask)]
    mu = train[mask].mean(0)
    mu[3] = train[:, :, 3][mask & (train[:, :, 4] == 0)].mean()
    clean = raw.clone()
    clean[:, :, 3].masked_fill_(raw[:, :, 4].bool(), float(mu[3]))
    sd = clean[: len(mask)][mask].std(0, unbiased=False).clamp_min(1e-6)
    return (clean - mu) / sd, mu, sd


def summarize(rows, scores, engine, votes):
    results = {}
    for name, values in scores.items():
        results[name] = [
            metrics(rank(r["ids"], s), votes[r["seed"]], engine.family)
            for r, s in zip(rows, values, strict=True)
        ]
    keys = ("ndcg@10", "recall@10")
    summary = {
        k: {field: fmean(r[field] for r in v) for field in keys}
        for k, v in results.items()
    }
    pairs = {}
    for first, second in (
        ("linear_plot", "linear_meta"),
        ("mlp_plot", "mlp_meta"),
        ("mlp_plot", "linear_plot"),
        ("mlp_plot", "adjusted"),
        ("linear_plot", "adjusted"),
    ):
        pairs[first + "_minus_" + second] = {
            key: paired(
                [v[key] for v in results[first]], [v[key] for v in results[second]]
            )
            for key in keys
        }
    return {"means": summary, "paired": pairs}


def jina_scores(engine, train, dev, training, development):
    scores = {}
    if (
        training["train"] != TRAIN
        or training["pools"] != POOLS
        or training["split"] != "train"
        or development.get("split", "development") != "development"
    ):
        raise ValueError("Wrong Jina split")
    for rows, blob in ((train, training), (dev, development)):
        if (
            blob["input"] != SOURCE
            or blob["catalog"] != CATALOG
            or blob["tier"] != "synopsis"
            or blob["revision"] != MODELS["jina35"][1]
            or set(blob["scores"]) != {r["qid"] for r in rows}
        ):
            raise ValueError("Wrong Jina snapshot")
        for row in rows:
            key = row["qid"]
            q, *items = [
                engine.works[i]["description"].strip()
                for i in [row["seed"], *row["ids"]]
            ]
            if key in scores or blob["evidence"][key] != fingerprint(
                json.dumps([q, items])
            ):
                raise ValueError("Unexpected synopsis or duplicate query")
            scores[key] = blob["scores"][key]
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--jina-train",
        type=Path,
        help="Pair Jina training scores with the development scores in features",
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    plots = json.loads(args.features.read_text())
    engine, train, dev, held, votes = dataset()
    rows = train + dev
    if args.jina_train:
        plots["scores"] = jina_scores(
            engine, train, dev, json.loads(args.jina_train.read_text()), plots
        )
    elif (
        plots["input"] != SOURCE
        or plots["catalog"] != CATALOG
        or plots["train"] != TRAIN
        or plots["pools"] != POOLS
        or plots["encoder"] != REVISION
        or set(plots["scores"]) != {r["qid"] for r in rows}
    ):
        raise ValueError("Mismatched synopsis snapshot")
    y, mask = targets(train, engine.family, votes, held)
    raw = torch.tensor(
        [features(engine, r, plots["scores"][r["qid"]]) for r in rows],
        dtype=torch.float64,
    )
    x, mu, sd = normalize(raw, mask)
    x = x.float()
    d = raw[len(train) :]
    fixed = d[:, :, :3].sum(-1)
    cosine = d[:, :, 3].masked_fill(d[:, :, 4].bool(), float(mu[3]))
    scores = {
        "metadata": d[:, :, 0].tolist(),
        "adjusted": fixed.tolist(),
        "synopsis": cosine.tolist(),
        "fixed_plot": (fixed + 0.35 * cosine).tolist(),
    }
    args.output.mkdir(exist_ok=False)
    history = {}
    for kind in ("linear", "mlp"):
        for variant, dim in (("meta", 3), ("plot", 5)):
            name = kind + "_" + variant
            preds = []
            history[name] = []
            for seed in SEEDS:
                model, h = fit(x[: len(train), :, :dim], y, mask, kind, seed)
                path = args.output / f"{name}-{seed}.pt"
                torch.save(
                    {
                        "state": model.state_dict(),
                        "mu": mu[:dim],
                        "sd": sd[:dim],
                        "features": FEATURES[:dim],
                        "plot_mean": float(mu[3]),
                    },
                    path,
                )
                restored = model_for(dim, kind)
                restored.load_state_dict(torch.load(path, weights_only=True)["state"])
                with torch.no_grad():
                    z = x[len(train) :, :, :dim]
                    pred = model(z).squeeze(-1)
                    torch.testing.assert_close(
                        pred, restored(z).squeeze(-1), rtol=0, atol=0
                    )
                    preds.append(pred)
                    scores[f"{name}_{seed}"] = pred.tolist()
                history[name].append(h)
            scores[name] = torch.stack(preds).mean(0).tolist()
            print(name, history[name], flush=True)
    report = {
        "train": len(train),
        "dev": len(dev),
        "train_supported": int((y > 0).sum()),
        "masked": int((~mask).sum()),
        "features": digest(args.features),
        "semantic_model": "jina35" if args.jina_train else "minilm",
        "training_features": digest(args.jina_train)
        if args.jina_train
        else digest(args.features),
        "code": digest(Path(__file__)),
        "history": history,
        **summarize(dev, scores, engine, votes),
    }
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    (args.output / "scores.json").write_text(
        json.dumps({"qids": [r["qid"] for r in dev], "scores": scores}, allow_nan=False)
    )
    print(report["means"])


if __name__ == "__main__":
    main()
