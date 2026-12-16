from collections import Counter

from evals.retrieval.matched_generate import generate


def work(i):
    return {
        "id": i,
        "title": f"Story {i}",
        "kind": "anime",
        "format": "TV",
        "genres": ["Adventure", "Magic"] + (["Horror"] if i == 5 else []),
        "tags": ["adventure", "magic", "friendship", "betrayal"],
        "description": "SECRET",
    }


def test_partition_before_pairing_and_exclude_diagnostic_family():
    works = [work(i) for i in range(8)]
    works[1]["title"] = "Story 0 Season 2"
    cases = [{"qid": "d", "query": "more like Story 0", "seed": 0}]
    targets = {
        s: {"single": 2, "multiple": 1, "genre": 1, "thematic": 1, "constraints": 1}
        for s in ("train", "validation", "test")
    }
    rows, report = generate(works, cases, targets)
    assert (rows, report) == generate(works[::-1], cases, targets)
    assert report["excluded"] == {"diagnostic": 1}
    assert "SECRET" not in str(rows)
    assert len({r["qid"] for r in rows}) == len(rows)
    assert len({r["query"] for r in rows}) == len(rows)
    assert Counter(i for r in rows for i in r["references"]) == dict.fromkeys(
        range(2, 8), 2
    )
    for s in targets:
        part = [r for r in rows if r["split"] == s]
        singles = [r["references"][0] for r in part if r["category"] == "single"]
        pair = next(r for r in part if r["category"] == "multiple")
        assert set(pair["references"]) == set(singles)
    constrained = [r for r in rows if r["category"] == "constraints"]
    assert len(constrained) == 1
    assert constrained[0]["exclude"] == ["Horror"]
    assert constrained[0]["split"] == next(
        r["split"] for r in rows if r["category"] == "genre"
    )
    assert all(r["include"] != ["adventure", "magic"] for r in rows)
    assert report["deficit"]["validation"]["genre"] == 1


def test_no_near_miss_or_low_support():
    rows, report = generate([work(i) for i in range(4)], [])
    assert report["actual"]["train"]["constraints"] == 0
    assert {r["category"] for r in rows} == {"single", "multiple", "thematic", "genre"}
    rows, _ = generate([work(1), work(2)], [])
    assert {r["category"] for r in rows} == {"single", "multiple"}
