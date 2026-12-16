from types import SimpleNamespace

import pytest

from training import experiment as exp


def engine():
    return SimpleNamespace(
        aliases={"harbor": {1}, "mirror": {2}},
        family={1: 10, 2: 20, 3: 30},
        works={
            1: {"title": "Harbor", "description": "story"},
            2: {"title": "Mirror"},
            3: {"title": "Lake"},
        },
        upcoming={3},
        query=lambda q, kind, k: {"hits": [{"id": 2}, {"id": 3}]},
    )


def test_default_and_comparison_share_one_pool(monkeypatch):
    def score(_, rows):
        assert rows[0]["ids"] == [2, 3]
        return {"0": [0.1, 0.8]}

    monkeypatch.setattr(exp, "live", score)
    monkeypatch.setattr(exp, "predict", lambda e, r, p: [p["0"]])
    query = ["anime like Harbor"]
    (only,) = exp.run(engine(), query, 1, False)
    (both,) = exp.run(engine(), query, 1, True)
    assert "hybrid" not in only
    assert only["jina-mlp"] == both["jina-mlp"] == ["Lake [upcoming]"]
    assert both["hybrid"] == ["Mirror"]


@pytest.mark.parametrize(
    "text", ["anime like Harbor and Mirror", "action anime", "anime like Missing"]
)
def test_reject_unsupported_before_inference(text):
    with pytest.raises(ValueError, match="one known title"):
        exp.retrieve(engine(), text)


def test_reference_and_candidate_checks():
    e = engine()
    e.family[2] = 10
    with pytest.raises(ValueError, match="franchise"):
        exp.retrieve(e, "anime like Harbor")
    e.works[1]["description"] = ""
    with pytest.raises(ValueError, match="synopsis"):
        exp.retrieve(e, "anime like Harbor")


def test_prediction_imputes_training_mean_and_averages_logits(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from training import fusion

    monkeypatch.setattr(exp, "BUNDLE", tmp_path)
    (tmp_path / "report.json").write_text('{"semantic_model":"jina35"}')
    monkeypatch.setattr(
        fusion,
        "features",
        lambda *args: [[0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.7, 0.0]],
    )
    for scale, seed in enumerate(fusion.SEEDS, 1):
        model = fusion.model_for(5, "mlp")
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            model[0].weight[0, 3] = 1
            model[2].weight[0, 0] = scale
        torch.save(
            {
                "features": fusion.FEATURES,
                "state": model.state_dict(),
                "sd": torch.ones(5),
                "mu": torch.zeros(5),
                "plot_mean": 0.5,
            },
            tmp_path / f"mlp_plot-{seed}.pt",
        )
    assert exp.predict(None, [{"qid": "q"}], {"q": []})[0] == pytest.approx([1.0, 1.4])


def shortened_title_engine():
    e = engine()
    e.works[0] = {"title": "Blue Harbor (Web)", "description": "short"}
    e.family[0] = e.family[1]
    e.first_tv = {10: 1}
    e.aliases.update({"blue harbor story": {0}, "blue harbor story tv": {1}})
    return e


def test_short_title_resolves_same_seed_for_retrieval_and_reranking():
    e = shortened_title_engine()
    text = "give me animes like blue harbor"
    assert exp.retrieve(e, text)["seed"] == 1
    assert "blue harbor" not in e.aliases
    assert exp.retrieve(e, text + " story")["seed"] == 0
    with pytest.raises(ValueError, match="one known title"):
        exp.retrieve(e, "anime like blue har")


def test_ambiguous_short_title_suggests_specific_titles():
    e = shortened_title_engine()
    e.aliases["blue harbor lake"] = {3}
    with pytest.raises(ValueError, match="ambiguous.*Lake"):
        exp.retrieve(e, "anime like blue harbor")


def test_short_title_preserves_filters_and_uses_same_seed_in_ranker():
    e = shortened_title_engine()
    local, plan = exp.resolve_reference(e, "anime like blue harbor without horror")
    assert plan.references == (1,)
    assert plan.exclude == ("horror",)
    assert local.aliases["blue harbor"] == {1}
    assert "blue harbor" not in e.aliases
