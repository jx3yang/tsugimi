from types import SimpleNamespace

import pytest

from training.expanded_replay import evidence
from training.union_replay import ARMS, pools
from training.union_report import outcome, validate


def fixture():
    ids = list(range(120))
    e = SimpleNamespace(
        family={i: i for i in range(122)},
        works={
            i: {
                "description": f"Story {i}",
                "kind": "anime",
                "metadata": {"status": "FINISHED"},
            }
            for i in range(122)
        },
    )
    row = {"seed": 120, "ids": ids[:100], "qid": "one"}
    saved = {
        "seed": 120,
        "methods": {m: {"ids": ids[:100], "extra": ids[100:]} for m in ARMS},
    }
    return e, row, saved


def test_immutable_prefix_eligibility_and_execution_rotation():
    e, r, g = fixture()
    jobs = list(pools(e, [r] * 3, [g] * 3))
    assert len(jobs) == 9 and [j["method"] for j in jobs[::3]] == list(ARMS)
    assert all(j["ids"] == list(range(120)) for j in jobs)
    e.works[105]["metadata"]["status"] = "UPCOMING"
    with pytest.raises(ValueError, match="Ineligible"):
        list(pools(e, [r], [g]))


@pytest.mark.parametrize(
    "error", ["seed", "prefix", "duplicate", "family", "short", "missing"]
)
def test_bad_pool_must_fail_before_scoring(error):
    e, r, g = fixture()
    if error == "seed":
        g["seed"] = 121
    if error == "prefix":
        g["methods"]["hybrid"]["ids"].reverse()
    if error == "duplicate":
        g["methods"]["shrunk"]["extra"][0] = 0
    if error == "family":
        e.family[119] = e.family[120]
    if error == "short":
        g["methods"]["penalized"]["extra"].pop()
    with pytest.raises(ValueError):
        list(pools(e, [r], [] if error == "missing" else [g]))


def test_validate_saved_evidence():
    e, r, g = fixture()
    job = next(pools(e, [r], [g]))
    result = dict(
        job,
        logits=[0.0] * 120,
        plots=[0.1] * 120,
        evidence=evidence(e, job),
        tokens=20000,
        seconds=2.0,
    )
    validate(e, job, result)
    for bad in (
        {"method": "other"},
        {"ids": job["ids"][::-1]},
        {"plots": [0.0] * 100},
        {"tokens": 200000},
        {"seconds": float("nan")},
        {"logits": [float("inf")] * 120},
    ):
        with pytest.raises(ValueError):
            validate(e, job, {**result, **bad})
    e.works[117]["description"] = "edited"
    with pytest.raises(ValueError, match="evidence"):
        validate(e, job, result)


def test_full_pool_recall_includes_low_ranked_tail_and_outside_labels():
    e, r, g = fixture()
    job = next(pools(e, [r], [g]))
    job["logits"] = list(range(120))
    # First result, last result, one outside, one unsupported.
    result = outcome(job, {119: 4, 0: 3, 121: 4, 115: 2}, e.family)
    assert result["pool_recall"] == pytest.approx(2 / 3)
    assert result["recall@10"] == pytest.approx(1 / 3)
    assert result["extra_top10"] == 10
    assert result["supported_extra_top10"] == result["extra_supported"] == 1
