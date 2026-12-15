from evals.retrieval.lm_student import write
from evals.retrieval.rank_diagnosis import agreement, inputs


def test_control_changes_only_query_or_position(tmp_path):
    rows = [
        {"query": q, "cards": list(cards)}
        for q in ("a", "b")
        for cards in ("ABCDEFGH", "HGFEDCBA")
    ]
    write(tmp_path / "eval.jsonl", rows)
    write(tmp_path / "train.jsonl", [{**rows[0], "pairs": [[0, 1]]}] * 8)
    out = inputs(tmp_path)
    assert out[:4] == rows
    assert [r["query"] for r in out[4:8]] == list("bbaa")
    assert [r["cards"] for r in out[4:8]] == [r["cards"] for r in rows]
    for shift in range(1, 4):
        i = (shift + 1) * 4
        assert out[i]["cards"] == rows[0]["cards"][shift:] + rows[0]["cards"][:shift]
        assert out[i]["cards"] == out[i + 1]["cards"][::-1]
        assert out[i]["query"] == out[i + 1]["query"] == "a"
    assert out[-2:] == rows[:2]
    assert agreement([2, 1, 3], [1, 2, 3]) == 2 / 3
