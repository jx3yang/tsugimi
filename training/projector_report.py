"""Score frozen predictions with all historically supported families in the denominator."""

import json
from pathlib import Path
from statistics import fmean

import torch

from evals.retrieval.ceiling import metrics
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank
from evals.retrieval.lm_student import read

from .assets import digest
from .fusion import SEEDS
from .projector_cache import OUT, reference
from .projector_fit import DATA, batch, predict, release


def evaluate(rows, preds, votes, family):
    scores = [
        metrics(rank(r["ids"], values), votes[r["seed"]], family)
        for r, values in zip(rows, preds, strict=True)
    ]
    return {k: [s[k] for s in scores] for k in ("ndcg@10", "recall@10", "recall@100")}


def main():
    engine, dev = reference()
    dest = OUT / "fit"
    data = read(dest / "predictions.json")
    if data["manifest"] != digest(DATA / "report.json") or data["dev"] != [
        r["qid"] for r in dev
    ]:
        raise ValueError("Different training snapshot or candidate lists")
    x, valid = batch(engine, dev)
    model = release()
    base = predict(model, x, valid)
    torch.testing.assert_close(base, torch.tensor(data["release"]), rtol=0, atol=0)
    model = model.float()
    predictions = {"release": base.tolist()}
    seeds = []
    for s in SEEDS:
        model.load_state_dict(torch.load(dest / f"projector-{s}.pt", weights_only=True))
        p = predict(model, x, valid)
        torch.testing.assert_close(
            p, torch.tensor(data["seeds"][str(s)]), rtol=0, atol=0
        )
        seeds.append(p)
        predictions[str(s)] = p.tolist()
    predictions["tuned"] = torch.stack(seeds).mean(0).tolist()
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    result = {k: evaluate(dev, v, votes, engine.family) for k, v in predictions.items()}
    summary = {
        k: {m: fmean(v) for m, v in scores.items()} for k, scores in result.items()
    }
    if any(r["recall@100"] != result["release"]["recall@100"] for r in result.values()):
        raise ValueError("Changed pool")
    changes = {
        m: paired(result["tuned"][m], result["release"][m])
        for m in ("ndcg@10", "recall@10")
    }
    print(
        json.dumps(
            {
                "means": summary,
                "delta": changes,
                "advance_to_fusion": changes["ndcg@10"]["ci95"][0] > 0
                and changes["recall@10"]["mean"] >= 0,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
