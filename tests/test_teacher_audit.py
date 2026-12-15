import pytest

from evals.retrieval.teacher_audit import gain_counts, rank


def test_reversing_every_preference_keeps_hybrid_on_tie():
    ids = list(range(1, 9))
    assert rank(ids, 12, ["ABCDEFGH", "ABCDEFGH"], {i: i for i in ids}, set())[0] == ids
    with pytest.raises(ValueError):
        rank(ids, 12, ["ABCDEFGH", "AABCDEFG"], {i: i for i in ids}, set())


def test_same_family_counts_once_using_best_gain():
    assert gain_counts({1: 4, 2: 6, 3: 1}, {1: 1, 2: 1, 3: 3}) == {1: 6, 3: 1}


def test_ceiling_uses_each_graph_and_keeps_tail_fixed():
    from types import SimpleNamespace

    from evals.retrieval.teacher_audit import audit

    family = {i: i for i in range(1, 12)}
    engine = SimpleNamespace(
        family=family, works={i: {"title": str(i)} for i in family}, upcoming=set()
    )
    cases = [
        {
            "qid": "x",
            "query": "anime like 11",
            "seed": 11,
            "ids": list(range(1, 9)),
            "tail": [9, 10],
        }
    ]
    labels = {"left": {"x": "ABCDEFGH"}, "right": {"x": "HGFEDCBA"}}
    result = audit(engine, cases, labels, {}, {11: {8: 20}}, {11: {4}})
    assert (
        result["binary_2025"]["oracle"]["mean"]
        == result["votes"]["oracle"]["mean"]
        == 1
    )
    assert result["coverage"]["observed_slots"] == 1


def test_rotation_preserves_all_supervised_comparisons():
    from evals.retrieval.position_probe import rotate

    row = {
        "cards": list("ABCDEFGH"),
        "pairs": [[0, 1], [5, 3], [4, 7]],
        "query": "test",
    }
    new = rotate(row)
    assert new["cards"] != row["cards"] and rotate(new) == row
    for (i, j), (x, y) in zip(row["pairs"], new["pairs"], strict=True):
        assert (row["cards"][i], row["cards"][j]) == (new["cards"][x], new["cards"][y])


def test_full_eval_keeps_training_bytes_and_checks_packets(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from evals.retrieval import full_eval
    from evals.retrieval.distill import packet
    from evals.retrieval.learn import digest
    from evals.retrieval.listwise import orders
    from evals.retrieval.lm_student import lines, read, write

    db = tmp_path / "db"
    db.touch()
    source = tmp_path / "pool"
    extra = tmp_path / "extra"
    out = tmp_path / "expanded"
    source.mkdir()
    extra.mkdir()
    engine = SimpleNamespace(
        works={i: {"title": str(i), "genres": []} for i in range(8)}
    )
    monkeypatch.setattr(full_eval, "Ranker", lambda db: engine)
    cases = [
        {"seed": i, "qid": str(i), "query": str(i), "ids": list(range(8))}
        for i in (8, 9)
    ]
    for name in ("private", "eval", "train", "requests"):
        write(source / f"{name}.jsonl", cases)
    for i, side in enumerate(("left", "right")):
        for row, base in zip(cases, [source / side, extra / f"{side}0"], strict=True):
            write(
                base.with_suffix(".jsonl"),
                [packet(engine, row, orders(row["ids"], row["seed"])[i])],
            )
            base.with_suffix(".json").write_text(json.dumps({row["qid"]: "ABCDEFGH"}))
    meta = {p.name: digest(p) for p in source.glob("*.jsonl")}
    (source / "data.json").write_text(json.dumps({**meta, "catalog": digest(db)}))
    full_eval.expand(source, extra, db, out)
    assert digest(out / "train.jsonl") == meta["train.jsonl"]
    assert len(lines(out / "left.jsonl")) == len(read(out / "right.json")) == 2
    (extra / "right0.jsonl").write_text("")
    with pytest.raises(ValueError, match="teacher input"):
        full_eval.expand(source, extra, db, tmp_path / "changed")
