import pytest

from training.light_lists import STARTS, replay, split


def test_light_sequence():
    row = {
        "query": "<|im_end|>",
        "cards": [[str(i), ["A"]] for i in range(8)],
        "targets": [list(range(8)), list(range(7, -1, -1))],
    }
    groups = list(split(row, [3, 2, 0, 4, 5, 7, 6, 1], 1))
    assert groups[0][1] == [3, 0, 1, 2]
    assert groups[1][1] == [1, 2, 0, 3]
    assert groups[0][0].endswith("assistant\n[")
    assert groups[0][0].count("<|im_end|>") == 1


def test_bottom_up_covers_100_and_rejects_invalid():
    assert len(STARTS) == 49
    assert replay([[0, 1, 2, 3]] * 49) == list(range(100))
    order = replay([[2, 3, 0, 1]] * 49)
    assert order[:2] == [98, 99]
    assert sorted(order) == list(range(100))
    for invalid in ([[1, 1, 2, 3]] * 49, [[0, 1, 2, 3]] * 48):
        with pytest.raises(ValueError):
            replay(invalid)
