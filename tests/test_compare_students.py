import json
from types import SimpleNamespace

import pytest

from evals.retrieval import compare_students as comparison
from evals.retrieval import lm_student as lm


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    db = tmp_path / "catalog"
    db.write_text("synthetic")
    engine = SimpleNamespace(family={i: i for i in range(1, 13)}, upcoming=set())
    monkeypatch.setattr(lm, "edges", lambda *_: {1: {3: 10}, 2: {3: 10}})
    cases = [
        {"qid": str(seed), "seed": seed, "ids": list(range(3, 11)), "tail": [11, 12]}
        for seed in [1, 2]
    ]
    runs = []
    for k in ("first", "second"):
        data, run = tmp_path / k, tmp_path / (k + "-run")
        runs.append((data, run))
        data.mkdir()
        run.mkdir()
        lm.write(data / "train.jsonl", [{"query": k}])
        lm.write(data / "private.jsonl", cases)
        for name in ("eval", "left", "right"):
            lm.write(data / f"{name}.jsonl", [])
        meta = {p.name: lm.digest(p) for p in data.glob("*.jsonl")}
        meta["catalog"] = lm.digest(db)
        (data / "data.json").write_text(json.dumps(meta))
        (run / "adapter.safetensors").write_text(k)
        recipe = {
            "train": meta["train.jsonl"],
            "readout": "letter",
            "adapter": lm.digest(run / "adapter.safetensors"),
            "model": "model",
            "revision": "revision",
        }
        (run / "run.json").write_text(json.dumps(recipe))
        preds = run / "predictions.json"
        preds.write_text(
            json.dumps(
                {
                    "eval": meta["eval.jsonl"],
                    "train": recipe["train"],
                    "checkpoint": lm.digest(run / "run.json"),
                    "base": ["ABCDEFGH"] * 4,
                    "tuned": ["HGFEDCBA"] * 4,
                }
            )
        )
        metrics = lm.assess(engine, db, data, preds, db)
        (run / "metrics.json").write_text(json.dumps(metrics))
    return engine, db, db, runs


def test_compare_students(experiment):
    report = comparison.compare(*experiment)
    assert report["queries"] == 2
    assert report["teacher_queries"] == report["teacher_pairs"] == 0
    assert len(report["runs"]) == 2
    for row in report["runs"]:
        assert row["delta_vs_hybrid"]["teacher_pair_accuracy"] is None
        assert row["delta_vs_base"]["mean_order_tau"] == 0
        assert row["tuned"]["mean_order_tau"] == -1
        assert row["delta_vs_hybrid"]["observed_vote_ndcg@10"] == 0


@pytest.mark.parametrize(
    "change", ["labels", "metrics", "adapter", "training", "repeat"]
)
def test_mismatch(experiment, change):
    runs = experiment[-1]
    data, run = runs[1]
    if change == "labels":
        for side in ("left", "right"):
            (data / f"{side}.json").write_text("{}")
    elif change == "metrics":
        (run / "metrics.json").write_text("{}")
    elif change == "adapter":
        (run / "adapter.safetensors").write_text("changed")
    elif change == "training":
        (data / "train.jsonl").write_text("changed")
    else:
        runs[1] = runs[0]
    with pytest.raises(ValueError):
        comparison.compare(*experiment)


def test_teacher_coverage_and_split_hash(experiment):
    engine, db, graph, runs = experiment
    for data, run in runs:
        meta = lm.read(data / "data.json")
        for side, order in (("left", "ABCDEFGH"), ("right", "HGFEDCBA")):
            packet = data / f"{side}.jsonl"
            packet.write_text('{"qid":"1"}\n')
            meta[packet.name] = lm.digest(packet)
            (data / f"{side}.json").write_text(json.dumps({"1": order}))
        (data / "data.json").write_text(json.dumps(meta))
        result = lm.assess(engine, db, data, run / "predictions.json", graph)
        (run / "metrics.json").write_text(json.dumps(result))
    report = comparison.compare(*experiment)
    assert report["teacher_queries"] == 1
    assert report["teacher_pairs"] == 28
    assert report["runs"][0]["delta_vs_base"]["teacher_pair_accuracy"] == 0

    data, run = runs[1]
    private = data / "private.jsonl"
    cases = lm.lines(private)
    cases[1]["tail"].reverse()
    private.write_text("".join(json.dumps(case) + "\n" for case in cases))
    meta = lm.read(data / "data.json")
    meta[private.name] = lm.digest(private)
    (data / "data.json").write_text(json.dumps(meta))
    # Different slots 9–10, but no vote on either, so aggregates still match.
    with pytest.raises(ValueError, match="Different evaluation"):
        comparison.compare(*experiment)


def test_matched_difference():
    assert comparison.paired([], []) is None
    with pytest.raises(ValueError):
        comparison.paired([0.5], [])
    assert comparison.paired([0.75, 0.5], [0.5, 0.25]) == {
        "queries": 2,
        "mean": 0.25,
        "ci95": [0.25, 0.25],
        "wins": 2,
        "losses": 0,
    }


def test_multi_probe_position_tie_and_label_reversal():
    from evals.retrieval.listwise import orders
    from evals.retrieval.multi_probe import measure

    ids = list(range(8))
    a, b = orders(ids, 0)[0][:2]
    groups = {
        "teacher": [{"ids": ids, "pairs": [[a, b]]}],
        "community": [{"ids": ids, "pairs": [[b, a]]}],
    }
    assert measure(groups, ["ABCDEFGH", "HGFEDCBA"]) == {
        "teacher": [1.0],
        "community": [0.0],
        "order_tau": [1.0],
    }
    assert measure(groups, ["ABCDEFGH", "ABCDEFGH"]) == {
        "teacher": [0.5],
        "community": [0.5],
        "order_tau": [-1.0],
    }
    with pytest.raises(ValueError, match="Missing predictions"):
        measure(groups, ["ABCDEFGH"])


def test_title_only_and_swapped_queries():
    from evals.retrieval.multi_probe import rotate_queries, title_control

    prompts = [{"query": q, "cards": [i]} for i, q in enumerate("aabb")]
    moved = rotate_queries(prompts)
    assert [p["query"] for p in moved] == list("bbaa")
    assert [p["cards"] for p in moved] == [p["cards"] for p in prompts]
    a = {"pairs": [[1, 2], [3, 4]]}
    b = {"pairs": [[2, 1], [4, 3]]}
    assert title_control([{"pairs": [[1, 2]]}], {"teacher": [a], "community": [b]}) == {
        "teacher": 0.75,
        "community": 0.25,
    }


def test_reversal_control_disallows_title_shortcut():
    from evals.retrieval.listwise import orders
    from evals.retrieval.multi_probe import reversals

    ids = list(range(8))
    rows = [{"ids": ids, "pairs": [p]} for p in [[0, 1], [1, 0], [1, 0]]]
    predictions = [
        "".join("ABCDEFGH"[order.index(title)] for title in ids)
        for i in range(3)
        for order in orders(ids, i)
    ]
    assert reversals(rows, predictions) == {"matched_reversals": 1, "accuracy": 0.5}
    predictions[2:4] = [s[::-1] for s in predictions[2:4]]
    assert reversals(rows, predictions)["accuracy"] == 1
