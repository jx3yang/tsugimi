from types import SimpleNamespace

import pytest

from training import reference_ablation as study


def test_raw_receives_text_only_and_never_resolves_or_filters(monkeypatch):
    text = "Anime like Example, no horror"

    def encode(queries):
        assert queries == [text]
        return [[0.1, 0.2]]

    engine = SimpleNamespace(
        channel=SimpleNamespace(encoder=SimpleNamespace(encode_queries=encode))
    )

    def rank(local, original, work, vector, include, exclude, groups):
        assert local is engine
        assert original == text == work["description"]
        assert work["id"] == -1 and work["title"] is None
        assert not (work["genres"] or work["tags"] or include or exclude or groups)
        assert vector == [0.1, 0.2]
        return {"ids": [7, 42]}

    monkeypatch.setattr(study.discovery, "rank", rank)
    assert study.raw(engine, text) == [7, 42]


def test_seed_leakage_is_counted_and_reference_replay_fails_on_drift(monkeypatch):
    case = {"seed": 100, "query": "Anime like Example", "family": 100, "labels": [0]}
    ids = list(range(100))
    frozen = {**case, "ids": ids, "metrics": [1, 1, 1]}
    engine = SimpleNamespace(
        works=dict.fromkeys(range(101)),
        family={i: i for i in range(101)},
        aliases={"example": {100}},
        _rank=lambda *_: [{"id": i} for i in ids],
    )
    off = [100, *range(1, 100)]
    monkeypatch.setattr(study, "raw", lambda *_: off)
    row = study.evaluate(engine, case, frozen)
    assert row["off"]["self10"] and row["off"]["self100"]
    assert not row["on"]["self100"]
    assert [row["off"][k] for k in study.METRICS] == [0, 0, 0]
    assert [row["on"][k] for k in study.METRICS] == [1, 1, 1]
    off[0], off[10] = off[10], off[0]
    assert not study.score(engine, case, off)["self10"]
    assert study.score(engine, case, off)["self100"]
    with pytest.raises(ValueError, match="scope"):
        study.score(engine, case, off[:-1])
    with pytest.raises(ValueError, match="families"):
        study.score(engine, case, [1] * 100)
    with pytest.raises(ValueError, match="Frozen Hybrid"):
        study.evaluate(engine, case, dict(frozen, ids=ids[::-1]))
    engine.aliases.clear()
    with pytest.raises(ValueError, match="Reference drift"):
        study.evaluate(engine, case, frozen)
