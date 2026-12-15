from types import SimpleNamespace

import pytest

from evals.retrieval.scale_point import prepare


def test_full_pool_preserves_preferences_and_excludes_reference_families():
    engine = SimpleNamespace(
        family={i: i for i in range(10)},
        works={i: {"title": str(i), "genres": ["Comedy"]} for i in range(8)},
    )
    pool = [
        {
            "source": "gpt-6.3-astra",
            "query": str(i),
            "references": [8],
            "ids": list(reversed(range(8))),
            "pairs": [[2, 1]],
        }
        for i in range(10000)
    ]
    rows = prepare(engine, pool, {9})
    assert len(rows) == 10000
    assert rows[0]["pairs"] == [[5, 6]]
    assert rows[0]["reference_ids"] == [8]
    assert rows[0]["reference"] == [] and not any(rows[0]["plots"])
    for forbidden in (0, 8):
        with pytest.raises(ValueError, match="held-out"):
            prepare(engine, pool, {forbidden})
    with pytest.raises(ValueError, match="distinct"):
        prepare(engine, pool + [pool[0]], set())
