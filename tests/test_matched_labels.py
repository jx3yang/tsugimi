import json

import pytest

from evals.retrieval.matched import fingerprint, render
from evals.retrieval.matched_cards import card
from evals.retrieval.matched_labels import bind, labels


def test_independent_view_files(tmp_path):
    views = {}
    hashes = {}
    for j, view in enumerate("abc"):
        views[view] = [
            render(str(i), [], [card({"title": str((k + j) % 4)}) for k in range(4)])
            for i in range(4)
        ]
        if view != "c":
            text = json.dumps(
                {
                    str(i): {"digest": fingerprint(line), "abstain": True}
                    for i, line in enumerate(views[view])
                }
            )
            (tmp_path / f"{view}.answers").write_text(text)
            hashes[view] = fingerprint(text)
    sessions = {"a": "one", "b": "two"}
    answers = bind(tmp_path, sessions, hashes)
    rows, conflicts = labels(views, answers)
    assert (
        len(rows) == 4
        and not conflicts
        and all(r["status"] == "abstained" for r in rows)
    )
    with pytest.raises(ValueError):
        bind(tmp_path, {"a": "one", "b": "one"}, hashes)
    with pytest.raises(ValueError):
        bind(tmp_path, sessions, hashes | {"a": "stale"})
    with pytest.raises(ValueError):
        labels(views, answers | {"c": {"0": {}}})
