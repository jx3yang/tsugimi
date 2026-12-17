import json
from types import SimpleNamespace

import pytest

from training import supervision as s
from training.supervision_inventory import inventory


def fake():
    family = {i: i for i in range(105)}
    family[102] = 1
    family[103] = 2

    def rank(plan, kind, k, query):
        assert plan.excluded_references == (1,)
        assert (kind, k, query) == ("anime", 100, "")
        return [{"id": i} for i in range(2, 102)]

    return SimpleNamespace(
        _rank=rank,
        family=family,
        works={i: {"description": "story"} for i in family},
    )


ROWS = [{"qid": "a", "seed": 0}]
VOTES = {0: {102: 9, 2: 3, 103: 7, 3: 2}}


def test_training_excludes_before_attention_and_takes_peak_family_gain():
    engine = fake()
    rows, counts = s.build(engine, ROWS, VOTES, {1})
    assert counts == {"kept": 1}
    assert rows == [
        {
            "qid": "a",
            "seed": 0,
            "ids": list(range(2, 102)),
            "gains": [3.0] + [0.0] * 99,
            "fold": s.fold_of(0),
        }
    ]
    engine.works[2]["description"] = " "
    assert s.build(engine, ROWS, VOTES, {1}) == ([], {"missing_support": 1})
    engine.works[0]["description"] = " "
    assert s.build(engine, ROWS, VOTES, {1}) == ([], {"missing_query": 1})


def test_fold_removes_reverse_edges_and_rejects_leaked_candidates():
    engine = fake()
    assert s.build(engine, ROWS, {0: {102: 8}}, {1}) == ([], {"no_eligible_edge": 1})
    with pytest.raises(ValueError, match="Reserved seed"):
        s.build(engine, ROWS, VOTES, {0})
    for bad in (0, 1, 3):
        engine.family[4] = bad
        with pytest.raises(ValueError, match="Family collision"):
            s.build(engine, ROWS, VOTES, {1})


def test_inventory_handles_overlap_and_missing_plots_without_creating_votes():
    engine = fake()
    engine.works[4]["description"] = ""
    rows = [{"category": "single", "references": [0]}]
    out = inventory(engine, rows, VOTES, {0: {2, 3, 4, 5, 102}}, {1})
    assert out["old_slots"] == 2
    assert out["new_slots"] == 3
    assert out["incremental_slots"] == 1
    assert out["union_slots"] == 3
    assert out["seeds_only_new"] == 0


def test_private_bundle_rejects_wrong_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "OUT", tmp_path)
    rows, counts = s.build(fake(), ROWS, VOTES, {1})
    payload = json.dumps(rows[0], separators=(",", ":")) + "\n"
    monkeypatch.setattr(
        s, "EXPECTED", {"train.jsonl": s.sha256(payload.encode()).hexdigest()}
    )
    s.save(rows, counts, {"sources": s.SNAPSHOT, "files": {}})
    path = tmp_path / "train.jsonl"
    assert s.load() == rows
    path.write_text("changed")
    with pytest.raises(ValueError, match="supervision manifest"):
        s.load()
    report = json.loads((tmp_path / "report.json").read_text())
    report["files"]["train.jsonl"]["sha256"] = s.digest(path)
    (tmp_path / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="supervision manifest"):
        s.load()


@pytest.mark.parametrize("bad", [-1, 5, 1.0, True, "test"])
def test_fold_boundaries(bad):
    with pytest.raises(ValueError, match="Invalid fold"):
        s.filename(bad)


def test_held_family_can_recur_as_candidate_only_when_not_a_held_reference():
    from training.supervision_report import summary

    engine = fake()
    rows, _ = s.build(engine, ROWS, VOTES, {1})
    held = [{"seed": 1, "ids": [2, 101, 104]}]
    stats = summary(rows, engine.works, engine.family, held, set())
    assert stats["held_candidate_slots_seen"] == 2
    with pytest.raises(ValueError, match="held family"):
        summary(rows, engine.works, engine.family, [{"seed": 103}], set())


def test_underfilled_pool_is_discarded():
    engine = fake()
    engine._rank = lambda *args: [{"id": 2}]
    assert s.build(engine, ROWS, VOTES, {1}) == ([], {"underfilled": 1})
