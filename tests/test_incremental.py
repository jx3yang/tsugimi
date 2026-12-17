from types import SimpleNamespace

import pytest

from training import incremental as runner
from training import incremental_report as audit


def setup_case():
    ids = list(range(6))
    engine = SimpleNamespace(
        aliases={},
        family={i: i for i in ids},
        works={
            i: {
                "format": "TV" if i == 0 else "MOVIE",
                "metadata": {},
                "description": "plot",
            }
            for i in ids
        },
    )
    case = {
        "qid": "one",
        "scenario": "sample",
        "intent": "format",
        "query": "movie only",
        "constraints": {"format": "movie"},
    }
    old = {"status": "ok", "ids": ids}
    new = {"route": "discovery", "ids": {"structured": ids[1:], "on": ids[1:]}}
    return engine, case, old, new


def test_rank_changes_use_final_order_and_reuse_only_identical_jobs(monkeypatch):
    engine, case, old, new = setup_case()
    monkeypatch.setattr(audit, "format_only", lambda *args: True)
    monkeypatch.setattr(audit, "paired_completion", lambda groups: {})
    calls = []

    def score(_, job):
        calls.append(job)
        return job["ids"][::-1]

    monkeypatch.setattr(runner, "score", score)
    record = runner.evaluate(engine, case, old, new)
    assert len(calls) == 2
    report = audit.report(engine, [(case, old, new)], [record])
    # The invalid first retrieved item is sixth after reranking.
    assert report["compliance"]["format"]["studio"]["complete"] == 1
    assert not report["rank_changes"]["studio to on"]["changed5"]
    assert report["rank_changes"]["studio to on"]["changed10"] == 1
    record["ranked"]["studio"] = old["ids"]
    report = audit.report(engine, [(case, old, new)], [record])
    assert report["compliance"]["format"]["studio"]["bad"] == 1
    assert report["rank_changes"]["studio to on"]["changed5"] == 1


def test_same_candidate_ids_do_not_imply_equal_model_inputs(monkeypatch):
    engine, case, old, new = setup_case()
    case.update(query="chill and comfy", intent="mood", constraints={})
    new["ids"] = {"structured": old["ids"], "on": old["ids"]}
    calls = []

    def score(_, job):
        calls.append(job)
        return job["ids"]

    monkeypatch.setattr(runner, "score", score)
    record = runner.evaluate(engine, case, old, new)
    assert not record["same_inputs"] and len(calls) == 2
    assert (
        calls[0]["reference_work"]["description"]
        != calls[1]["reference_work"]["description"]
    )
    assert calls[0]["discovery"]["metadata"] and not calls[1]["discovery"]["metadata"]
    case["query"] = "a quiet story"
    assert runner.evaluate(engine, case, old, new) == {
        "qid": "one",
        "same_inputs": True,
    }
    new["ids"]["on"] = list(reversed(old["ids"]))
    assert not runner.evaluate(engine, case, old, new)["same_inputs"]


def test_reject_missing_changed_or_uncertifiable_ranks():
    engine, case, old, new = setup_case()
    jobs = runner.jobs(engine, case, old, new)
    with pytest.raises(ValueError, match="Missing final"):
        audit.check(engine, case, jobs, {"qid": "one", "same_inputs": False})
    record = {
        "qid": "one",
        "same_inputs": False,
        "ranked": {k: v["ids"] for k, v in jobs.items()},
    }
    record["ranked"]["on"] = [1, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        audit.check(engine, case, jobs, record)
    new["ids"] = {"structured": old["ids"], "on": old["ids"]}
    with pytest.raises(ValueError, match="certify"):
        runner.evaluate(engine, case, old, new)


def test_unknown_duration_and_empty_results_are_never_compliant():
    engine, case, _, _ = setup_case()
    limits = {**case["constraints"], "duration_lt_seconds": 5000}
    c = audit.constraints(engine.works, [1, 2, 3, 4], limits)
    assert c["unknown"] == 4 and c["missing"] == 1 and c["complete"] == 0
    assert audit.constraints(engine.works, [], limits)["missing"] == 5


def test_failed_studio_lookup_counts_as_empty(monkeypatch):
    engine, case, old, new = setup_case()
    case.update(
        query="something that feels like it exists", intent="implicit", constraints={}
    )
    old.update(status="misrouted", ids=[])

    def error(*args):
        raise ValueError("Unknown title 'it exists'")

    monkeypatch.setattr(runner.experiment, "prepare", error)
    monkeypatch.setattr(runner, "score", lambda _, job: job["ids"] if job else [])
    record = runner.evaluate(engine, case, old, new)
    case.update(scenario="case", variant="direct")
    other = dict(case, variant="indirect", qid="two")
    result = audit.report(
        engine, [(case, old, new), (other, old, new)], [record, dict(record, qid="two")]
    )
    assert result["coverage"]["implicit_empty_studio"] == 2
    assert result["coverage"]["implicit_empty_on"] == 0


def test_format_only_pass_preserves_prompt_and_filters(monkeypatch):
    engine, case, old, _ = setup_case()
    case["query"] = "a comfy movie without horror"
    engine.channel = SimpleNamespace(
        encoder=SimpleNamespace(encode_queries=lambda t: [[1]])
    )
    baseline = runner.discovery.profile(case["query"])[0]
    treatment = runner.virtual(
        baseline["description"], old["ids"][1:], baseline["genres"]
    )

    def rank(local, query, work, vector, include, exclude, any_of):
        assert set(local.works) == set(range(1, 6))
        assert work["description"] == baseline["description"]
        assert exclude == ("horror",) and not include and not any_of
        return {"ids": list(local.works)}

    monkeypatch.setattr(runner.discovery, "rank", rank)
    assert audit.format_only(engine, case, {"on": treatment})
    assert not audit.format_only(
        engine, case, {"on": runner.virtual(case["query"], old["ids"][1:], [])}
    )
    assert len(engine.works) == 6


def test_title_reuse_requires_equal_plans_and_candidate_order(monkeypatch, tmp_path):
    from tsugimi.intent import Intent

    values = {
        "rows": [{"qid": "one", "seed": 5, "ids": [2, 3]}],
        "scores": {"combined": [[0.0, 1.0]]},
    }
    folder = tmp_path / "cf-tuned-v1"
    folder.mkdir()
    import json

    (folder / "scores.json").write_text(json.dumps(values))
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(
        audit,
        "digest",
        lambda path: (
            audit.SOURCE
            if path == audit.INPUT
            else "3783ef2773d7f81406a849c6f5407d115e2f7db0583f2b5a119f246f28be7ad4"
        ),
    )
    monkeypatch.setattr(
        audit, "lines", lambda _: [{"qid": "one", "query": "anime like Demo"}]
    )
    monkeypatch.setattr(audit, "edges", lambda *_: {5: {3: 4}})
    engine = SimpleNamespace(aliases={"demo": {5}}, family={2: 2, 3: 3, 5: 5})
    monkeypatch.setattr(
        audit.experiment, "retrieve", lambda *_: {"seed": 5, "ids": [2, 3]}
    )
    assert audit.historical(engine)["ndcg@10"] == 1
    monkeypatch.setattr(
        audit.experiment, "retrieve", lambda *_: {"seed": 5, "ids": [3, 2]}
    )
    with pytest.raises(ValueError, match="Cannot reuse"):
        audit.historical(engine)
    monkeypatch.setattr(
        audit.experiment, "checked_parse", lambda *_: Intent("similar", (2,))
    )
    with pytest.raises(ValueError, match="changed historical"):
        audit.historical(engine)


def test_completion_delta_groups_related_requests_and_preserves_regressions():
    good = {"studio": True, "structured": True, "on": True}
    gain = {"studio": False, "structured": True, "on": True}
    loss = {"studio": True, "structured": False, "on": False}
    groups = {
        "one": {"exclusion": good, "format": gain},
        "two": {"exclusion": loss, "format": good},
    }
    result = audit.paired_completion(groups)
    assert result["studio"] == result["on"] == 0.75
    delta = result["on_minus_studio"]
    assert delta["wins"] == delta["losses"] == 1
    assert delta["scenarios"] == 2 and delta["mean"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        audit.paired_completion({"one": {"format": gain}})
