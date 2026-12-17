"""Fit the matched audience ablation on CPU, then evaluate saved predictions separately."""

import argparse
import json
from math import log
from pathlib import Path
from statistics import fmean

import torch

from evals.retrieval.ceiling import metrics, recall
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank
from evals.retrieval.jina_snapshot import INPUT
from evals.retrieval.lm_student import lines, read

from . import cf_graph, fusion, supervision
from .assets import digest
from .union_replay import GRAPH, GRAPH_SHA, pools

OUT = cf_graph.DIR
SCORES = OUT / "scores.json"
META, BOTH = "metadata", "audience"
ARMS = (META, BOTH)
TRAIN_SHA = "0f30de8ab049ee46d67ce88280f0b0239c14386c02358fa7e6e4c691220ef173"


def validate(rows, family, banned, size):
    seen = set()
    for row in rows:
        seed = family[row["seed"]]
        ids = row["ids"]
        groups = {family[i] for i in ids} | {seed}
        if (
            seed in seen
            or len(ids) != size
            or len(groups) != size + 1
            or groups & banned
        ):
            raise ValueError("Duplicate or reserved family")
        seen.add(seed)
    if len({r["qid"] for r in rows}) != len(rows) or not seen:
        raise ValueError("Invalid request identifiers")


def requests(engine):
    if (
        digest(GRAPH) != GRAPH_SHA
        or digest(supervision.OUT / "train.jsonl") != TRAIN_SHA
    ):
        raise ValueError("Changed training pool or comparison graph")
    train = supervision.load()
    validate(train, engine.family, supervision.reserved(engine.family), 100)
    base = lines(INPUT)
    extra = [j for j in pools(engine, base, read(GRAPH)) if j["method"] == "penalized"]
    validate(base, engine.family, set(), 100)
    validate(extra, engine.family, set(), 120)
    return {"train": train, "hybrid": base, "walk": extra}


def features(engine, rows, counts, index):
    result = []
    for row in rows:
        ids = row["ids"]
        # Use only the three metadata columns from the existing feature recipe.
        missing = [0.0 if engine.works[i]["description"].strip() else None for i in ids]
        meta = fusion.features(engine, row, missing)
        result.append(
            [
                m[:3] + cf_graph.audience(counts, index, row["seed"], i)
                for m, i in zip(meta, ids, strict=True)
            ]
        )
    return torch.tensor(result)


def stats(train):
    observed = train[:, :, 5] == 0
    if not observed.any():
        raise ValueError("No audience overlap")
    mu = train.mean((0, 1))
    mu[3:5] = train[observed][:, 3:5].mean(0)
    sd = center(train, mu).std((0, 1), unbiased=False).clamp_min(1e-6)
    return mu, sd


def center(x, mu):
    residual = x - mu
    residual[:, :, 3:5].masked_fill_(x[:, :, 5:].bool(), 0)
    return residual


def transform(x, mu, sd, arm):
    if arm not in ARMS or not torch.isfinite(x).all():
        raise ValueError("Invalid arm or inputs")
    z = center(x, mu) / sd
    if arm == META:
        z[:, :, 3:] = 0
    return z


def targets(rows):
    g = torch.tensor([r["gains"] for r in rows])
    if (g < 0).any() or not torch.isfinite(g).all() or (g.sum(1) <= 0).any():
        raise ValueError("Invalid community gains")
    return g / g.sum(1, keepdim=True)


def preflight(x, y):
    mu, sd = stats(x)
    a, b = (transform(x, mu, sd, arm) for arm in ARMS)
    if (
        not torch.equal(a[:, :, :3], b[:, :, :3])
        or a[:, :, 3:].any()
        or not b[:, :, 3:].any()
    ):
        raise ValueError("Ablation mismatch")
    torch.manual_seed(17)
    model = fusion.model_for(6, "mlp")
    test = b[:2]
    logits = model(test).squeeze(-1)
    torch.testing.assert_close(model(test.flip(1)).squeeze(-1), logits.flip(1))
    mask = torch.ones_like(y[:2], dtype=torch.bool)
    torch.testing.assert_close(
        fusion.loss(torch.zeros_like(logits), y[:2], mask),
        torch.tensor(log(y.shape[1])),
    )
    loss = fusion.loss(logits, y[:2], mask)
    loss.backward()
    norms = [p.grad.norm().item() for p in model.parameters()]
    if not all(t > 0 and t < float("inf") for t in norms):
        raise ValueError("Missing gradients")
    print("preflight", float(loss.detach()), norms)


def inputs(engine, rows):
    counts, index = cf_graph.load()
    raw = {k: features(engine, r, counts, index) for k, r in rows.items()}
    for k, x in raw.items():
        print(
            k,
            tuple(x.shape),
            "observed",
            int((x[:, :, 5] == 0).sum()),
            "first",
            x[0, 0].tolist(),
            flush=True,
        )
    return raw


def predict(model, x):
    with torch.no_grad():
        return model(x).squeeze(-1)


def fit(raw, y, rows):
    mu, sd = stats(raw["train"])
    mask = torch.ones_like(y, dtype=torch.bool)
    result = {
        k: [{"qid": r["qid"], "seed": r["seed"], "ids": r["ids"]} for r in rows[k]]
        for k in ("hybrid", "walk")
    }
    weights = {}
    for arm in ARMS:
        data = {k: transform(x, mu, sd, arm) for k, x in raw.items()}
        scores = {k: [] for k in result}
        for seed in fusion.SEEDS:
            model, history = fusion.fit(data["train"], y, mask, "mlp", seed)
            path = OUT / f"{arm}-{seed}.pt"
            with path.open("xb") as f:
                torch.save(
                    {"state": model.state_dict(), "mu": mu, "sd": sd, "arm": arm}, f
                )
            weights[path.name] = digest(path)
            saved = torch.load(path, weights_only=True)
            restored = fusion.model_for(6, "mlp")
            restored.load_state_dict(saved["state"])
            for k, predictions in scores.items():
                expected = predict(model, data[k])
                actual = predict(
                    restored, transform(raw[k], saved["mu"], saved["sd"], saved["arm"])
                )
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                predictions.append(actual)
            print(arm, seed, history, flush=True)
        for k, values in scores.items():
            for row, v in zip(
                result[k], torch.stack(values).mean(0).tolist(), strict=True
            ):
                row[arm] = v
    with SCORES.open("x") as f:
        json.dump(
            {
                "train": TRAIN_SHA,
                "graph": digest(cf_graph.MANIFEST),
                "weights": weights,
                "pools": result,
            },
            f,
            allow_nan=False,
        )
    print("scores", digest(SCORES))


def verify(raw, rows, saved):
    if saved["train"] != TRAIN_SHA or saved["graph"] != digest(cf_graph.MANIFEST):
        raise ValueError("Inputs changed")
    mu, sd = stats(raw["train"])
    for k in ("hybrid", "walk"):
        entries = saved["pools"][k]
        for r, s in zip(rows[k], entries, strict=True):
            if any(r[key] != s[key] for key in ("qid", "seed", "ids")):
                raise ValueError("Different list")
        for arm in ARMS:
            values = []
            for seed in fusion.SEEDS:
                path = OUT / f"{arm}-{seed}.pt"
                if digest(path) != saved["weights"][path.name]:
                    raise ValueError("Changed checkpoint")
                artifact = torch.load(path, weights_only=True)
                if (
                    artifact["arm"] != arm
                    or not torch.equal(mu, artifact["mu"])
                    or not torch.equal(sd, artifact["sd"])
                ):
                    raise ValueError("Changed scaling or arm")
                model = fusion.model_for(6, "mlp")
                model.load_state_dict(artifact["state"])
                values.append(predict(model, transform(raw[k], mu, sd, arm)))
            torch.testing.assert_close(
                torch.stack(values).mean(0),
                torch.tensor([r[arm] for r in entries]),
                rtol=0,
                atol=0,
            )


def summary(entries, family, votes):
    pool = fmean(
        recall(r["ids"], votes[r["seed"]], family, (len(r["ids"]),))[
            f"recall@{len(r['ids'])}"
        ]
        for r in entries
    )
    results = {
        arm: [
            metrics(rank(r["ids"], r[arm]), votes[r["seed"]], family) for r in entries
        ]
        for arm in ARMS
    }
    out = {"pool_recall": pool}
    for key in ("ndcg@10", "recall@10"):
        values = {arm: [row[key] for row in results[arm]] for arm in ARMS}
        out[key] = {arm: fmean(v) for arm, v in values.items()}
        out[key]["difference"] = paired(values[BOTH], values[META])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["check", "fit", "report"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine = cf_graph.engine()
    rows = requests(engine)
    raw = inputs(engine, rows)
    y = targets(rows["train"])
    preflight(raw["train"], y)
    if args.step == "fit":
        fit(raw, y, rows)
    elif args.step == "report":
        saved = read(SCORES)
        verify(raw, rows, saved)
        votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
        report = {
            k: summary(saved["pools"][k], engine.family, votes)
            for k in ("hybrid", "walk")
        }
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
