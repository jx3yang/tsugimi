import json

import pytest

from evals.retrieval.adjudicate import adjudicate
from evals.retrieval.annotate import Review


def review(folder, grades, *, reverse=False, text="Clouds"):
    folder.mkdir()
    cards = [
        {
            "qid": "q",
            "query": "Sky",
            "kind": "anime",
            "work_id": i,
            "work_kind": "anime",
            "title": f"Story {i}",
            "text": text,
            "credit": "Source",
        }
        for i in (1, 2, 3)
    ]
    if reverse:
        cards.reverse()
    pool = folder / "pool.jsonl"
    pool.write_text("".join(json.dumps(card) + "\n" for card in cards))
    result = Review(pool, folder / "grades.tsv")
    result.write({("q", i): g for i, g in enumerate(grades, 1)})
    return result


def test_blind_dispute_and_resume(tmp_path):
    first = review(tmp_path / "first", [0, 1, 2])
    review(tmp_path / "second", [2, 1, 0], reverse=True)
    stats = adjudicate(tmp_path)
    assert stats["exact_agreement"] == pytest.approx(1 / 3)
    assert stats["linear_weighted_kappa"] == pytest.approx(-0.5)
    assert stats["disputes"] == stats["severe"] == 2
    final = tmp_path / "final.tsv"
    assert not final.exists()
    folder = tmp_path / "disputes"
    pool = folder / "pool.jsonl"
    disputed = Review(pool, folder / "grades.tsv")
    assert [c for c in first.cards if c.work_id != 2] == disputed.cards
    disputed.write({("q", 1): 1})
    with pytest.raises(ValueError, match="incomplete"):
        adjudicate(tmp_path)
    assert not final.exists()
    disputed.write({("q", 1): 1, ("q", 3): 2})
    assert adjudicate(tmp_path)["finalized"]
    assert Review(tmp_path / "first/pool.jsonl", final).read() == {
        ("q", 1): 1,
        ("q", 2): 1,
        ("q", 3): 2,
    }
    assert adjudicate(tmp_path)["finalized"]
    disputed.write({("q", 1): 0, ("q", 3): 2})
    with pytest.raises(ValueError):
        adjudicate(tmp_path)


def test_unanimous_constant_grade(tmp_path):
    review(tmp_path / "first", [1, 1, 1])
    review(tmp_path / "second", [1, 1, 1], reverse=True)
    stats = adjudicate(tmp_path)
    assert stats["exact_agreement"] == 1 and stats["linear_weighted_kappa"] is None
    assert stats["finalized"] and not (tmp_path / "disputes").exists()


@pytest.mark.parametrize("failure", ["incomplete", "unstamped", "different", "edited"])
def test_refuse_bad_inputs(tmp_path, failure):
    review(tmp_path / "first", [0, 1, 2])
    second = review(
        tmp_path / "second",
        [0, 1] if failure == "incomplete" else [0, 1, 2],
        text="New" if failure == "different" else "Clouds",
    )
    if failure == "unstamped":
        second.stamp.unlink()
    if failure == "edited":
        second.stamp.write_text("changed")
    with pytest.raises(ValueError):
        adjudicate(tmp_path)
    assert not (tmp_path / "final.tsv").exists()
