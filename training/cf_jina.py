"""Add frozen Jina to matched 100-candidate audience controls. Requires private marker caches."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import torch

from evals.retrieval.ceiling import metrics
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank
from evals.retrieval.jina_snapshot import ROOT
from evals.retrieval.lm_student import read

from . import cf_fusion as cf
from . import cf_graph, fusion, supervision
from .assets import digest

OUT = ROOT / "cf-jina-v1"
ARMS = ("audience", "jina", "combined")


def restore_missing(scores, valid):
    if (
        scores.shape != valid.shape
        or valid.dtype != torch.bool
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Invalid synopsis slots")
    return [
        [s if keep else None for s, keep in zip(values, mask, strict=True)]
        for values, mask in zip(scores.tolist(), valid.tolist(), strict=True)
    ]


def raw(engine, rows, head, graph, reference=None):
    from . import projector_cache, projector_fit

    states, valid = projector_fit.batch(engine, rows)
    scores = projector_fit.predict(head, states, valid)
    plots = restore_missing(scores, valid)
    if reference is not None:
        for row, values in zip(rows, plots, strict=True):
            expected = reference[row["qid"]]
            if [v is None for v in values] != [v is None for v in expected]:
                raise ValueError("Changed coverage")
            projector_cache.parity(row, values, expected)
    return assemble(engine, rows, graph, plots)


def assemble(engine, rows, graph, plots):
    merged = []
    for row, values in zip(rows, plots, strict=True):
        features = fusion.features(engine, row, values)
        merged.append(
            [
                x[:3] + cf_graph.audience(*graph, row["seed"], i) + x[3:]
                for x, i in zip(features, row["ids"], strict=True)
            ]
        )
    return torch.tensor(merged)


def stats(train):
    mu, sd = cf.stats(train[:, :, :6])
    cosine = train[:, :, 6]
    observed = train[:, :, 7] == 0
    if not observed.any():
        raise ValueError("No observed synopsis scores")
    mean = cosine[observed].mean()
    semantic = train[:, :, 6:].clone()
    semantic[:, :, 0].masked_fill_(~observed, mean)
    center = torch.stack((mean, semantic[:, :, 1].mean()))
    scale = semantic.std((0, 1), unbiased=False).clamp_min(1e-6)
    return torch.cat((mu, center)), torch.cat((sd, scale))


def transform(x, mu, sd, arm):
    if arm not in ARMS or x.shape[-1] != 8 or not torch.isfinite(x).all():
        raise ValueError("Invalid ablation")
    meta_cf = cf.transform(
        x[:, :, :6], mu[:6], sd[:6], cf.META if arm == "jina" else cf.BOTH
    )
    semantic = (x[:, :, 6:] - mu[6:]) / sd[6:]
    semantic[:, :, 0].masked_fill_(x[:, :, 7].bool(), 0)
    if arm == "audience":
        semantic.zero_()
    return torch.cat((meta_cf, semantic), dim=2)


def preflight(train, dev):
    mu, sd = stats(train)
    for x in (train, dev):
        audience, jina, both = (transform(x, mu, sd, k) for k in ARMS)
        if (
            audience[:, :, 6:].any()
            or jina[:, :, 3:6].any()
            or not torch.equal(audience[:, :, :6], both[:, :, :6])
            or not torch.equal(jina[:, :, :3], both[:, :, :3])
            or not torch.equal(jina[:, :, 6:], both[:, :, 6:])
            or not both[:, :, 6].any()
            or not both[:, :, 3].any()
        ):
            raise ValueError("Ablation mismatch")
        print(
            x.shape, "missing plots", int(x[:, :, 7].sum()), "first", x[0, 0].tolist()
        )
    return mu, sd


def manifest(train, dev, rows):
    return {
        "train": cf.TRAIN_SHA,
        "graph": cf_graph.GRAPH_ID,
        "features": [
            sha256(t.contiguous().numpy().tobytes()).hexdigest() for t in (train, dev)
        ],
        "rows": [{k: r[k] for k in ("qid", "seed", "ids")} for r in rows],
    }


def checkpoint(path, arm, mu, sd, dev):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if (
        arm != saved["arm"]
        or not torch.equal(mu, saved["mu"])
        or not torch.equal(sd, saved["sd"])
    ):
        raise ValueError("Changed checkpoint settings")
    model = fusion.model_for(8, "mlp")
    model.load_state_dict(saved["state"])
    return cf.predict(model, transform(dev, mu, sd, arm))


def run(train, dev, rows, y, fit, *, destination=None):
    folder = destination if destination is not None else OUT
    mu, sd = preflight(train, dev)
    report = manifest(train, dev, rows)
    if fit:
        folder.mkdir(mode=0o700)
    path = folder / "scores.json"
    scores, weights = {}, {}
    mask = torch.ones_like(y, dtype=torch.bool)
    for arm in ARMS:
        x = transform(train, mu, sd, arm)
        predictions = []
        for seed in fusion.SEEDS:
            file = folder / f"{arm}-{seed}.pt"
            if fit:
                model, history = fusion.fit(x, y, mask, "mlp", seed)
                print(arm, seed, history, flush=True)
                with file.open("xb") as f:
                    torch.save(
                        {"state": model.state_dict(), "mu": mu, "sd": sd, "arm": arm}, f
                    )
            weights[file.name] = digest(file)
            pred = checkpoint(file, arm, mu, sd, dev)
            if fit:
                expected = cf.predict(model, transform(dev, mu, sd, arm))
                torch.testing.assert_close(pred, expected, rtol=0, atol=0)
            predictions.append(pred)
        scores[arm] = torch.stack(predictions).mean(0).tolist()
    report.update(weights=weights, scores=scores)
    if fit:
        with path.open("x") as f:
            json.dump(report, f, allow_nan=False)
        print("scores", digest(path))
    elif report != read(path):
        raise ValueError("Inputs, weights or predictions changed")
    return scores


def summarize(rows, scores, family, votes):
    results = {
        arm: [
            metrics(rank(row["ids"], values), votes[row["seed"]], family)
            for row, values in zip(rows, scores[arm], strict=True)
        ]
        for arm in ARMS
    }
    report = {}
    for key in ("ndcg@10", "recall@10", "recall@100"):
        values = {arm: [r[key] for r in result] for arm, result in results.items()}
        report[key] = {arm: fmean(v) for arm, v in values.items()}
        if key == "recall@100":
            if any(v != values["combined"] for v in values.values()):
                raise ValueError("Changed pool")
        else:
            for baseline in ("audience", "jina"):
                report[key]["combined_minus_" + baseline] = paired(
                    values["combined"], values[baseline]
                )
    report["advance_to_review"] = (
        report["ndcg@10"]["combined_minus_audience"]["ci95"][0] > 0
        and report["recall@10"]["combined_minus_audience"]["mean"] >= 0
    )
    return report


def main():
    from . import projector_cache, projector_fit

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("check", "fit", "report"))
    args = p.parse_args()
    torch.set_num_threads(1)
    engine, dev = projector_cache.reference()
    if digest(supervision.OUT / "train.jsonl") != cf.TRAIN_SHA:
        raise ValueError("Changed training supervision")
    train = supervision.load()
    cf.validate(train, engine.family, supervision.reserved(engine.family), 100)
    cf.validate(dev, engine.family, set(), 100)
    for name, rows in (("dev", dev), ("train", train)):
        ready = sum(
            (projector_cache.OUT / (projector_cache.key(r) + ".sha256")).exists()
            for r in rows
        )
        print(name, "cached", ready, "of", len(rows), flush=True)
        if ready != len(rows):
            raise ValueError("Incomplete marker-state cache")
    graph = cf_graph.load()
    head = projector_fit.release()
    query = raw(engine, dev, head, graph, read(projector_cache.CACHE)["scores"])
    fit = raw(engine, train, head, graph)
    y = cf.targets(train)
    if args.step == "check":
        preflight(fit, query)
        return
    scores = run(fit, query, dev, y, args.step == "fit")
    if args.step == "report":
        votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
        print(
            json.dumps(
                summarize(dev, scores, engine.family, votes), indent=2, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
