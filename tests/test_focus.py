from itertools import product
from random import Random
from types import SimpleNamespace

import pytest

from evals.retrieval.focus_data import contrasts, snippet
from evals.retrieval.focus_score import combine, opposing


def test_opposing_queries_require_the_request():
    engine = SimpleNamespace(
        works={
            i: {
                "title": str(i),
                "genres": ["Music" if i < 4 else "Drama"],
                "description": "sample",
            }
            for i in range(8)
        },
        family={i: i for i in range(8)},
    )
    rows = contrasts(engine, set(range(8)), [("Music", "Drama")], 1, Random(42), False)
    assert rows[0]["query"] != rows[1]["query"]
    assert rows[0]["ids"] == rows[1]["ids"]
    assert len(rows[0]["pairs"]) == 16
    votes = [int(i < 4) for i in rows[0]["ids"]]
    wrong = [votes, votes[::-1]] * 2
    assert opposing(rows, wrong) == {"pair": [0.5], "both": [False], "switch": [False]}
    right = wrong[:2] + [[-v for v in x] for x in wrong[:2]]
    assert opposing(rows, right) == {"pair": [1.0], "both": [True], "switch": [True]}
    rows[1]["pairs"] = list(product(range(4), range(4)))
    with pytest.raises(ValueError, match="Unmatched"):
        opposing(rows, right)


def test_blend_and_missing_plot():
    ids = list(range(8))
    logits = [1, 2, 0, -1, -2, -3, -4, -5]
    a, b, ranked, blend = combine(ids, logits, logits[::-1], ids)
    assert a == b == ranked
    assert ranked[0] == 1 and blend[0] == 0
    assert snippet(None) == ""
    assert snippet("<p>Two</p> words") == "Two words"
    assert len(snippet("word " * 40).split()) == 24
    with pytest.raises(ValueError):
        combine(ids, [float("nan")] * 8, logits, ids)
