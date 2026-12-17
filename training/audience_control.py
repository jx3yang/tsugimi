"""Isolate marginal degree, pair coverage and numerical overlap in CPU fusion."""

import argparse
import json
from math import log, log1p
from pathlib import Path
from statistics import fmean

import torch

from evals.retrieval.ceiling import metrics, recall
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank
from evals.retrieval.jina_snapshot import ROOT
from evals.retrieval.lm_student import read

from . import cf_fusion as cf
from . import cf_graph, fusion
from .assets import digest

OUT = ROOT / "audience-control-v1"
ARMS = {"metadata": 3, "degrees": 5, "coverage": 6, "overlap": 8}
POOLS = ("hybrid", "walk")


def features(engine, rows, counts, index):
    raw = cf.features(engine, rows, counts, index)
    degree = {key: log1p(int(counts[i, i])) for key, i in index.items()}
    popularity = torch.tensor(
        [
            [[degree.get(r["seed"], 0.0), degree.get(i, 0.0)] for i in r["ids"]]
            for r in rows
        ]
    )
    # Preserve marginal evidence even if there are too few shared fans.
    return torch.cat((raw[:, :, :3], popularity, raw[:, :, 5:], raw[:, :, 3:5]), dim=2)


def center(x, mu):
    if (
        x.ndim != 3
        or x.shape[-1] != 8
        or not torch.isfinite(x).all()
        or not ((x[:, :, 5] == 0) | (x[:, :, 5] == 1)).all()
    ):
        raise ValueError("Invalid audience features")
    z = x - mu
    z[:, :, 6:].masked_fill_(x[:, :, 5:6].bool(), 0)
    return z


def stats(train):
    observed = train[:, :, 5] == 0
    if not observed.any():
        raise ValueError("No observed pairs")
    mu = train.mean((0, 1))
    mu[6:] = train[observed][:, 6:].mean(0)
    return mu, center(train, mu).std((0, 1), unbiased=False).clamp_min(1e-6)


def transform(x, mu, sd, arm):
    z = center(x, mu) / sd
    z[:, :, ARMS[arm] :] = 0
    return z


def check(x, y):
    print("first", x[0, 0].tolist(), flush=True)
    mu, sd = stats(x)
    full = transform(x, mu, sd, "overlap")
    for arm, n in ARMS.items():
        a = transform(x, mu, sd, arm)
        if not torch.equal(a[:, :, :n], full[:, :, :n]) or a[:, :, n:].any():
            raise ValueError("Ablation mask changed")
        torch.manual_seed(17)
        model = fusion.model_for(8, "mlp")
        logits = model(a[:2]).squeeze(-1)
        torch.testing.assert_close(model(a[:2].flip(1)).squeeze(-1), logits.flip(1))
        mask = torch.ones_like(y[:2], dtype=torch.bool)
        torch.testing.assert_close(
            fusion.loss(torch.zeros_like(logits), y[:2], mask),
            torch.tensor(log(y.shape[1])),
        )
        value = fusion.loss(logits, y[:2], mask)
        value.backward()
        norms = [p.grad.norm().item() for p in model.parameters()]
        if (
            not all(0 < v < float("inf") for v in norms)
            or model[0].weight.grad[:, n:].any()
        ):
            raise ValueError("Invalid gradients")
        print(arm, value.item(), norms, flush=True)


def entries(rows):
    return [{key: r[key] for key in ("qid", "seed", "ids")} for r in rows]


def replay(raw, rows, y, *, fit):
    """Save complete predictions or verify them before reading development votes."""
    scale = stats(raw["train"])
    if fit:
        OUT.mkdir(mode=0o700)
    path = OUT / "scores.json"
    saved = None if fit else read(path)
    result = {
        "train": cf.TRAIN_SHA,
        "graph": cf_graph.GRAPH_ID,
        "weights": {},
        "pools": {k: entries(rows[k]) for k in POOLS},
    }
    for arm in ARMS:
        x = {k: transform(data, *scale, arm) for k, data in raw.items()}
        outputs = {k: [] for k in POOLS}
        for seed in fusion.SEEDS:
            ck = OUT / f"{arm}-{seed}.pt"
            if fit:
                model, history = fusion.fit(
                    x["train"], y, torch.ones_like(y, dtype=torch.bool), "mlp", seed
                )
                with ck.open("xb") as f:
                    torch.save(
                        {
                            "state": model.state_dict(),
                            "mu": scale[0],
                            "sd": scale[1],
                            "arm": arm,
                        },
                        f,
                    )
                print(arm, seed, history, flush=True)
            h = digest(ck)
            if saved is not None and saved["weights"][ck.name] != h:
                raise ValueError("Checkpoint changed")
            result["weights"][ck.name] = h
            item = torch.load(ck, weights_only=True)
            if (
                item["arm"] != arm
                or not torch.equal(item["mu"], scale[0])
                or not torch.equal(item["sd"], scale[1])
            ):
                raise ValueError("Arm or scaling changed")
            restored = fusion.model_for(8, "mlp")
            restored.load_state_dict(item["state"])
            for k in POOLS:
                pred = cf.predict(restored, x[k])
                if fit:
                    torch.testing.assert_close(
                        cf.predict(model, x[k]), pred, atol=0, rtol=0
                    )
                if not torch.isfinite(pred).all():
                    raise ValueError("Nonfinite prediction")
                outputs[k].append(pred)
        for k in POOLS:
            scores = torch.stack(outputs[k]).mean(0).tolist()
            for r, s in zip(result["pools"][k], scores, strict=True):
                r[arm] = s
    if fit:
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False)
        print("saved", digest(path))
    elif result != saved:
        raise ValueError("Saved predictions or inputs changed")
    return result["pools"]


def summary(pool, family, votes):
    size = len(pool[0]["ids"])
    result = {
        "pool_recall": fmean(
            recall(r["ids"], votes[r["seed"]], family, (size,))[f"recall@{size}"]
            for r in pool
        )
    }
    scores = {
        arm: [metrics(rank(r["ids"], r[arm]), votes[r["seed"]], family) for r in pool]
        for arm in ARMS
    }
    for key in ("ndcg@10", "recall@10"):
        values = {arm: [s[key] for s in v] for arm, v in scores.items()}
        result[key] = {arm: fmean(v) for arm, v in values.items()}
        for a, b in (
            ("overlap", "coverage"),
            ("coverage", "degrees"),
            ("degrees", "metadata"),
            ("overlap", "metadata"),
        ):
            result[key][f"{a}-{b}"] = paired(values[a], values[b])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["check", "fit", "report"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine = cf_graph.engine()
    rows = cf.requests(engine)
    counts, index = cf_graph.load()
    raw = {k: features(engine, r, counts, index) for k, r in rows.items()}
    y = cf.targets(rows["train"])
    print("first development", raw["hybrid"][0, 0].tolist())
    check(raw["train"], y)
    if args.step == "check":
        return
    saved = replay(raw, rows, y, fit=args.step == "fit")
    if args.step == "report":
        votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
        print(
            json.dumps(
                {k: summary(saved[k], engine.family, votes) for k in POOLS},
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
