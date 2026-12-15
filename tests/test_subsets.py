import json

import pytest

from evals.retrieval.distill import TEACHER
from evals.retrieval.learn import digest
from evals.retrieval.lm_student import lines, read, write
from evals.retrieval.subsets import build
from evals.retrieval.training_pool import balanced


@pytest.fixture()
def source(tmp_path):
    source = tmp_path / "pool"
    source.mkdir()
    cards = {i: [str(i), []] for i in range(8)}
    rows = [
        {
            "query": str(i),
            "qid": str(i),
            "source": kind,
            "ids": list(cards),
            "pairs": [[i % 8, (i + 1) % 8]],
        }
        for i, kind in enumerate([TEACHER, "audience", "constraints"] * 5)
    ]
    write(source / "requests.jsonl", rows)
    write(source / "train.jsonl", [x for row in rows for x in balanced(row, cards)])
    for name in ("left", "right", "private", "eval"):
        write(source / f"{name}.jsonl", [{"case": name}])
    meta: dict = {f.name: digest(f) for f in source.glob("*.jsonl")}
    meta.update(teacher=TEACHER, teacher_files={"sample": "hash"})
    (source / "data.json").write_text(json.dumps(meta))
    return source


def test_equal_budget_arms(source, tmp_path):
    out = tmp_path / "a"
    build(source, out, 4)
    build(source, tmp_path / "b", 4)
    selected = {}
    for arm in ("teacher", "community", "mixed"):
        folder = out / arm
        meta = read(folder / "data.json")
        assert meta == read(tmp_path / "b" / arm / "data.json")
        assert meta["summary"]["presentations"] == 32
        assert meta["summary"]["wins_per_slot"] == 4
        assert meta["eval.jsonl"] == digest(source / "eval.jsonl")
        assert all(meta[p.name] == digest(p) for p in folder.glob("*.jsonl"))
        assert bool(meta["teacher"]) == (arm != "community")
        requests = lines(folder / "requests.jsonl")
        selected[arm] = {r["qid"] for r in requests}
        assert len(selected[arm]) == 4
        assert lines(folder / "train.jsonl") == [
            x
            for r in requests
            for x in balanced(r, {i: [str(i), []] for i in range(8)})
        ]
    assert meta["summary"]["sources"] == {TEACHER: 2, "audience": 2}
    for arm in ("teacher", "community"):
        assert len(selected[arm] & selected["mixed"]) == 2
    with pytest.raises(FileExistsError):
        build(source, out, 4)


def test_refuse_drift_and_short_pool(source, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Insufficient"):
        build(source, out, 6)
    (source / "train.jsonl").write_text("")
    with pytest.raises(ValueError, match="Changed"):
        build(source, out, 4)
    assert not out.exists()


def test_matched_only_varies_pair_direction(source, tmp_path):
    from evals.retrieval.subsets import matched

    records = lines(source / "requests.jsonl")
    teacher = [
        {**r, "source": TEACHER, "pairs": [r["pairs"][0][::-1], [0, 6]]}
        for r in records
        if r["source"] == "audience"
    ]
    groups = matched(records, teacher, 4)
    for i, (t, c, m) in enumerate(zip(*groups.values(), strict=True)):
        assert t["qid"] == c["qid"] == m["qid"]
        assert t["pairs"] == [c["pairs"][0][::-1]]
        assert m == (c if i % 2 else t)
    teacher[0]["query"] = "changed"
    with pytest.raises(ValueError, match="drift"):
        matched(records, teacher, 4)
