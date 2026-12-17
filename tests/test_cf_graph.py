"""Synthetic checks for audience features excluding any raw profiles."""

import math

import pytest

from training import cf_graph


def test_overlap_and_threshold():
    assert cf_graph.values(100, 400, 50) == pytest.approx([0.125, math.log(51), 0])
    assert cf_graph.values(0, 0, 0) == [0, 0, 1]
    assert cf_graph.values(9, 9, 9) == [0, 0, 1]
    assert cf_graph.values(10, 10, 10) == pytest.approx([1 / 6, math.log(11), 0])
    with pytest.raises(ValueError):
        cf_graph.values(9, 10, 10)


def test_missing_index_and_symmetric_result():
    counts = {(0, 0): 10, (1, 1): 20, (0, 1): 10, (1, 0): 10}
    index = {2: 0, 4: 1}
    assert cf_graph.audience(counts, index, 2, 4) == cf_graph.audience(
        counts, index, 4, 2
    )
    assert cf_graph.audience(counts, index, 2, 8) == [0, 0, 1]
