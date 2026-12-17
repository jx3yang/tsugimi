"""Corrupt one component of a synthetic demo record at a time."""

import pytest

from evals.retrieval.demo_audit import digest, verify


@pytest.mark.parametrize(
    "fault",
    [
        "method",
        "query",
        "ids",
        "title",
        "order",
        "gif",
        "compare",
        "k",
        "reference",
        "candidates",
        "missing",
    ],
)
def test_demo_requires_exact_replay(tmp_path, fault):
    gif = tmp_path / "capture.gif"
    gif.write_bytes(b"fixture")
    row = {
        "query": "Anime like lighthouse",
        "reference": "Lighthouse",
        "candidates": 100,
        "ranked_ids": [42, 71],
        "titles": ["Coast", "Glass"],
    }
    entry = {
        "query": row["query"],
        "reference": row["reference"],
        "candidates": 100,
        "ranked_ids": {"tuned": [42, 71]},
        "tuned": ["Coast", "Glass"],
    }
    manifest = {
        "gif_sha256": digest(gif),
        "k": 2,
        "method": "tuned",
        "queries": [row.copy()],
    }
    verify(manifest, [entry], [row], gif)
    if fault == "ids":
        entry["ranked_ids"]["tuned"][0] = 41
    elif fault == "title":
        entry["tuned"][1] = "Tide"
    elif fault == "order":
        manifest["queries"][0]["ranked_ids"] = [71, 42]
    elif fault == "gif":
        gif.write_bytes(b"other version")
    elif fault == "compare":
        entry["ranked_ids"]["hybrid"] = [2, 3]
    elif fault == "missing":
        manifest["queries"] = []
    elif fault in {"method", "k"}:
        manifest[fault] = 1
    else:
        entry[fault] = "wrong"
    with pytest.raises((AssertionError, ValueError)):
        verify(manifest, [entry], [row], gif)
