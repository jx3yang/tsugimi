import json

import pytest

from evals.retrieval.distill import TEACHER
from evals.retrieval.learn import digest
from evals.retrieval.lm_student import lines, read, write
from evals.retrieval.teacher_queue import collect, prepare
from evals.retrieval.training_pool import balanced


@pytest.fixture
def example(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    cards = {i: [f"Title {i}", ["Drama"]] for i in range(8)}
    rows = [
        {
            "qid": f"src-{i}",
            "query": f"anime like {i}",
            "ids": list(range(8)),
            "pairs": [[0, 1]],
            "source": "audience" if i else TEACHER,
        }
        for i in range(34)
    ]
    write(source / "requests.jsonl", rows)
    write(source / "train.jsonl", [x for r in rows for x in balanced(r, cards)])
    for name in ("private", "left", "right", "eval"):
        write(source / f"{name}.jsonl", [{"test": name}])
    meta = {p.name: digest(p) for p in source.glob("*.jsonl")}
    (source / "data.json").write_text(json.dumps({**meta, "teacher": TEACHER}))
    queue = tmp_path / "queue"
    assert prepare(source, queue) == {"queued": 33}
    return source, queue, tmp_path / "output"


def test_blind_regrading_partial_batches(example):
    source, queue, output = example
    left, right = [lines(queue / side / "000.jsonl") for side in ("left", "right")]
    for a, b in zip(left, right, strict=True):
        assert set(a) == set(b) == {"qid", "query", "candidates"}
        assert list(a["candidates"].values()) == list(b["candidates"].values())[::-1]
        assert a["query"] == b["query"] != "anime like 0"
    answers = {r["qid"]: "ABCDEFGH" for r in left}
    (queue / "left/000.json").write_text(json.dumps(answers))
    right_answers = {qid: "HGFEDCBA" for qid in answers}
    (queue / "right/000.json").write_text(
        json.dumps({**right_answers, "q00001": None, "q00002": "ABCDEFGH"})
    )
    (queue / "left/001.json").write_text(json.dumps({"q00033": "ABCDEFGH"}))
    report = collect(source, queue, output)
    assert report["pending"] == report["disagreement"] == report["abstained"] == 1
    assert report["accepted"] == 30
    exported = lines(output / "requests.jsonl")
    assert len(exported) == 31
    assert exported[0] == lines(source / "requests.jsonl")[0]
    assert all(r["source"] == TEACHER for r in exported)
    order = [int(card[0].split()[1]) for card in left[2]["candidates"].values()]
    assert exported[1]["pairs"] == [
        [i, j] for n, i in enumerate(order) for j in order[n + 1 :]
    ]
    assert len(lines(output / "train.jsonl")) == 31 * 8
    for p in output.glob("*.jsonl"):
        assert read(output / "data.json")[p.name] == digest(p)
    assert digest(source / "eval.jsonl") == digest(output / "eval.jsonl")
    with pytest.raises(FileExistsError):
        collect(source, queue, output)


def test_partial_queue_checks_even_unpaired_answers_and_cards(example):
    source, queue, output = example
    path = queue / "left/001.json"
    path.write_text('{"q00033":"ABCDEFGG"}')
    with pytest.raises(ValueError, match="permutation"):
        collect(source, queue, output)
    path.write_text('{"wrong":null}')
    with pytest.raises(ValueError, match="unexpected"):
        collect(source, queue, output)
    path.write_text('{"q00033":null}')
    (queue / "right/001.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Changed teacher"):
        collect(source, queue, output)
    assert not output.exists()


def test_shared_labels_only():
    from evals.retrieval.label_agreement import agreement

    r = {"source": "audience", "qid": "a", "pairs": [[1, 2], [2, 3], [3, 4]]}
    t = {**r, "source": TEACHER, "pairs": [[1, 2], [3, 2], [4, 1]]}
    assert agreement([r], [t]) == {
        "audience": {
            "queries": 1,
            "agree": 1,
            "disagree": 1,
            "uncovered": 1,
            "queries_with_conflict": 1,
        }
    }
    with pytest.raises(ValueError, match="Unexpected"):
        agreement([r], [t, t])
    with pytest.raises(ValueError, match="Contradictory"):
        agreement([r], [{**t, "pairs": [[1, 2], [2, 1]]}])
