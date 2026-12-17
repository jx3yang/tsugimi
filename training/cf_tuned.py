"""Swap only the Jina similarity feature using out-of-fold training predictions."""

import argparse
import json
from pathlib import Path

import torch

from evals.retrieval.ceiling import metrics
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank
from evals.retrieval.lm_student import read

from . import cf_graph, projector_cache, supervision
from . import cf_jina as joint
from .assets import digest
from .fusion import SEEDS

OUT = joint.ROOT / "cf-tuned-v1"
SOURCE = "5108cc11ad15b610176067674979a178032862c7f807d1883fa11b13a4ca73a7"


def assemble(engine, rows, graph, values):
    mask = torch.tensor(
        [[bool(engine.works[i]["description"].strip()) for i in r["ids"]] for r in rows]
    )
    return joint.assemble(engine, rows, graph, joint.restore_missing(values, mask))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "fit", "report"))
    mode = parser.parse_args().mode
    torch.set_num_threads(1)
    engine, dev = projector_cache.reference()
    train = supervision.load()
    graph = cf_graph.load()
    src = projector_cache.OUT / "fit" / "predictions.json"
    frozen = joint.OUT / "scores.json"
    if (
        digest(src) != SOURCE
        or digest(frozen)
        != "5992e36d24d15dd444ce0214a085a2d5d80f48094a27d972ff02fe0aed13e8ce"
    ):
        raise ValueError("Unexpected predictions")
    model = read(src)
    if (
        model["manifest"] != digest(supervision.OUT / "report.json")
        or model["dev"] != [r["qid"] for r in dev]
        or set(model["oof"]) != {r["qid"] for r in train}
    ):
        raise ValueError("Wrong split")
    a = assemble(
        engine, train, graph, torch.tensor([model["oof"][r["qid"]] for r in train])
    )
    b = assemble(
        engine,
        dev,
        graph,
        torch.tensor([model["seeds"][str(s)] for s in SEEDS]).mean(0),
    )
    if mode == "check":
        joint.preflight(a, b)
        return
    scores = joint.run(
        a, b, dev, joint.cf.targets(train), mode == "fit", destination=OUT
    )
    old = read(frozen)
    if (
        old["rows"] != joint.manifest(a, b, dev)["rows"]
        or scores["audience"] != old["scores"]["audience"]
    ):
        raise ValueError("Control changed")
    if mode == "fit":
        return
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)

    def measures(pred):
        return [
            metrics(rank(r["ids"], s), votes[r["seed"]], engine.family)
            for r, s in zip(dev, pred, strict=True)
        ]

    result = joint.summarize(dev, scores, engine.family, votes)
    for arm in ("combined", "jina"):
        before, after = measures(old["scores"][arm]), measures(scores[arm])
        result[arm + "_vs_frozen"] = {
            m: paired([r[m] for r in after], [r[m] for r in before])
            for m in ("ndcg@10", "recall@10")
        }
    del result["advance_to_review"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
