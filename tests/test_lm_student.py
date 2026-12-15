import pytest

from evals.retrieval.lm_student import examples, stable_pairs


def test_mirrored_preferences_and_exclusion():
    s = {"ids": list(range(1, 9)), "seed": 9}
    family = {i: i for i in range(1, 10)}
    assert len(stable_pairs(s, ["ABCDEFGH", "HGFEDCBA"], family, {10})) == 28
    assert stable_pairs(s, ["ABCDEFGH", "ABCDEFGH"], family, {10}) == []
    with pytest.raises(ValueError):
        stable_pairs(s, ["ABCDEFGH", "HGFEDCBA"], family, {4})


def test_labels_are_remapped_after_shuffle():
    cards = {i: [str(i), ["Drama"]] for i in range(1, 9)}
    rows = examples("anime like A", cards, [(1, 2)], 4)
    assert len(rows) == 4
    for row in rows:
        i, j = row["pairs"][0]
        assert row["cards"][i][0] == "1" and row["cards"][j][0] == "2"


def test_evaluation_rejects_missing_or_reordered_inputs(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from evals.retrieval import lm_student as lm

    db = tmp_path / "catalog"
    db.write_text("synthetic")
    cases = [
        {"qid": str(seed), "seed": seed, "ids": list(range(3, 11)), "tail": [11, 12]}
        for seed in [1, 2]
    ]
    lm.write(tmp_path / "private.jsonl", cases)
    for name in ("eval", "left", "right"):
        lm.write(tmp_path / f"{name}.jsonl", [])
    meta = {p.name: lm.digest(p) for p in tmp_path.glob("*.jsonl")}
    meta.update({"catalog": lm.digest(db), "train.jsonl": "train"})
    (tmp_path / "data.json").write_text(json.dumps(meta))
    preds = tmp_path / "pred.json"
    data = {
        "eval": meta["eval.jsonl"],
        "train": "train",
        "base": ["ABCDEFGH"] * 4,
        "tuned": ["ABCDEFGH"] * 4,
    }
    preds.write_text(json.dumps(data))
    engine = SimpleNamespace(family={i: i for i in range(1, 13)}, upcoming=set())
    monkeypatch.setattr(lm, "edges", lambda *_: {1: {3: 10}, 2: {3: 10}})
    report = lm.assess(engine, db, tmp_path, preds, db)
    assert report["metrics"]["tuned"]["observed_vote_ndcg@10"] == 1
    assert report["metrics"]["tuned"]["mean_order_tau"] == -1
    data["tuned"].pop()
    preds.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Missing predictions"):
        lm.assess(engine, db, tmp_path, preds, db)
    lm.write(tmp_path / "changed.jsonl", cases[::-1])
    (tmp_path / "changed.jsonl").replace(tmp_path / "private.jsonl")
    with pytest.raises(ValueError, match="Changed evaluation"):
        lm.assess(engine, db, tmp_path, preds, db)
