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
    "text", ["anime like Harbor and Missing", "action anime", "anime like Missing"]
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


def test_punctuation_alias_with_filter():
    e = engine()
    e.aliases["harbor-side"] = {1}
    _, plan = exp.resolve_reference(e, "anime like harbor side without horror")
    assert plan.references == (1,)
    assert plan.exclude == ("horror",)
    assert "harbor side" not in e.aliases


def test_reference_gate(monkeypatch):
    from training import reference_seed as ref

    def item(i, **kwargs):
        return {
            "title": "Blue-Harbor",
            "synonyms": [],
            "type": "TV",
            "animeSeason": {"year": 2020},
            "tags": ["ecchi", "school"],
            "sources": [f"https://anilist.co/anime/{i}"],
        } | kwargs

    def enrich(works, data, path):
        for w in works:
            w.update(
                description="story",
                mal_rating="PG-13 - Teens" if w["id"] != 4 else "R+ - Excluded",
            )

    monkeypatch.setattr(ref, "enrich", enrich)
    rows = [
        item(1),
        item(2),
        item(3, isAdult=True),
        item(4, tags=["ecchi", "18+"]),
        item(5),
        item(5),
    ]
    works = ref.references({"data": rows}, None)
    assert [w["id"] for w in works] == [2]
    assert works[0]["tags"] == ["school"]
    assert ref.identify(works, ["blue harbor"]) == works[0]


def test_semantic_and_spelling_suggestions_are_separate(monkeypatch):
    np = pytest.importorskip("numpy")
    e = engine()
    e.works[2]["description"] = "other"
    e.channel = exp.SemanticChannel(np.array([1, 2]), np.eye(2), None, {})
    result = {"vector": [0, 1], "extra": {}}
    monkeypatch.setattr(exp.reference_search, "helper", lambda **kwargs: result)
    assert exp.reference_search.suggest(e, "harbr", 1) == {
        "spelling": ["Harbor"],
        "plot": ["Mirror"],
    }
    with pytest.raises(ValueError, match="Unknown title.*Harbor.*Mirror"):
        exp.retrieve(e, "anime like harbr", search=True)


def test_external_reference_stays_out_of_candidate_pool(monkeypatch):
    import json
    import sqlite3
    from contextlib import closing

    np = pytest.importorskip("numpy")

    def work(i, title):
        return {
            "id": i,
            "title": title,
            "aliases": [title.lower()],
            "tags": ["school"],
            "kind": "anime",
            "genres": ["Drama"],
            "year": 2022,
            "source": "fixture",
            "description": "story",
        }

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE works (id, kind, body)")
        db.execute(
            "INSERT INTO works VALUES (1, 'anime', ?)",
            (json.dumps(work(1, "Blue Harbor Movie")),),
        )
        db.execute(
            "INSERT INTO works VALUES (3, 'anime', ?)", (json.dumps(work(3, "Lake")),)
        )
        channel = exp.SemanticChannel(np.array([1, 3]), np.eye(2), None, {})
        e = exp.Ranker(db, method="hybrid", channel=channel)
        monkeypatch.setattr(
            exp.reference_search,
            "helper",
            lambda **kwargs: {"work": work(2, "Blue-Harbor"), "vector": [1.0, 0.0]},
        )
        result = exp.retrieve(e, "anime like blue harbor without horror", search=True)
        assert result["ids"] == [3]
        assert result["seed"] == 2
        assert set(e.works) == set(e.channel.ids) == {1, 3}
        assert "blue harbor" not in e.aliases


def test_one_word_reference_prefers_released_series_over_upcoming_film():
    e = engine()
    e.first_tv = {}
    e.family[3] = 10
    e.aliases.update({"haruki’s adventures": {1}, "haruki's adventures movie": {3}})
    query = "give me animes like haruki"
    local, plan = exp.resolve_reference(e, query)
    assert plan.references == (1,)
    assert local.aliases["haruki"] == {1}
    e.aliases["haruki explores"] = {2}
    with pytest.raises(ValueError, match="ambiguous"):
        exp.resolve_reference(e, query)
    assert exp.resolve_reference(e, "anime like haruk")[1].unresolved


def test_mood_discovery_uses_shared_query_and_keeps_exclusions(monkeypatch):
    from training import discovery

    e = engine()
    e.by_feature = {}
    captured = []

    def extend(engine, work, vector):
        captured.append(work)
        return SimpleNamespace(
            vectors={},
            _rank=lambda plan, *args: (
                [{"id": 1}] if plan.exclude == ("horror",) else []
            ),
        )

    monkeypatch.setattr(exp.reference_search, "extend", extend)
    monkeypatch.setattr(
        exp.reference_search, "helper", lambda **kwargs: {"vector": [1.0]}
    )
    query = "animes that are chill and comfy without horror"
    row = discovery.retrieve(e, query, -1)
    assert row["ids"] == [1]
    assert captured[0]["genres"] == ["iyashikei", "slice of life"]
    assert captured[0]["description"].startswith(query)
    assert "iyashikei" not in discovery.profile("not cozy")[0]["genres"]


def test_discovery_metadata_ignores_irrelevant_detail():
    from training.discovery import coverage

    requested = ["iyashikei", "slice of life"]
    assert coverage({"iyashikei", "school", "pets"}, requested) == 0.5
    assert coverage({"iyashikei"}, requested) == 0.5
    assert coverage({"iyashikei", "slice of life", "school"}, requested) == 1.0
    assert coverage({"school"}, []) == 0


def test_discovery_batch_uses_independent_prompts(monkeypatch):
    from training import discovery

    e = engine()

    def retrieve(engine, query, key):
        return {
            "seed": key,
            "query": query,
            "ids": [2, 3],
            "reference_work": {"title": None, "description": query},
            "discovery": {"prompt": query},
        }

    def score(engine, rows):
        assert [engine.works[r["seed"]]["description"] for r in rows] == queries
        return {r["qid"]: [0.1, 0.8] for r in rows}

    monkeypatch.setattr(discovery, "retrieve", retrieve)
    monkeypatch.setattr(exp, "live", score)
    monkeypatch.setattr(exp, "predict", lambda e, r, p: [p[r[0]["qid"]]])
    queries = ["animes that are chill and comfy", "shonen adventure anime"]
    results = exp.run(e, queries, 1, True)
    assert [r["reference"] for r in results] == [None, None]
    assert all(
        r["hybrid"] == ["Mirror"] and r["jina-mlp"] == ["Lake [upcoming]"]
        for r in results
    )
    assert set(e.works) == {1, 2, 3}


@pytest.mark.parametrize(
    ("join", "expected"),
    [("or", ["Lake [upcoming]", "Hill"]), ("and", ["Hill", "Lake [upcoming]"])],
)
def test_multi_reference_same_pool_and_reduction(monkeypatch, join, expected):
    e = engine()
    e.works[2]["description"] = "other story"
    e.works[4] = {"title": "Hill"}
    e.family[4] = 40

    def retrieve(plan, kind, k, query, *, best_match):
        assert plan.references == (1, 2)
        assert best_match == (join == "or")
        assert plan.exclude == ("horror",)
        return [{"id": 4}, {"id": 3}]

    e._rank = retrieve

    def score(engine, rows):
        assert [r["seed"] for r in rows] == [1, 2]
        assert all(r["ids"] == [4, 3] for r in rows)
        return {
            r["qid"]: v for r, v in zip(rows, [[0.7, 0.9], [0.7, 0.1]], strict=True)
        }

    monkeypatch.setattr(exp, "live", score)
    monkeypatch.setattr(exp, "predict", lambda e, rows, p: [p[r["qid"]] for r in rows])
    (result,) = exp.run(e, [f"anime like Harbor {join} Mirror without horror"], 2, True)
    assert result["references"] == ["Harbor", "Mirror"]
    assert result["hybrid"] == ["Hill", "Lake [upcoming]"]
    assert result["jina-mlp"] == expected


def test_hybrid_only_skips_jina_and_fusion(monkeypatch):
    def unexpected(*args):
        pytest.fail("hybrid must not load Jina or fusion checkpoints")

    monkeypatch.setattr(exp, "live", unexpected)
    monkeypatch.setattr(exp, "predict", unexpected)
    (row,) = exp.run(engine(), ["anime like Harbor"], 1, False, method="hybrid")
    assert row["hybrid"] == ["Mirror"]
    assert exp.DEFAULT == "jina-mlp" and exp.DEFAULT not in row


def test_plot_search_does_not_force_incidental_genre():
    from training.discovery import profile

    assert profile("a detective who solves mysterious murders")[1] == ()
    assert profile("a detective who solves mysterious murders without gore")[2] == (
        "gore",
    )


def test_bare_seed_keeps_original_query_and_checks_collisions():
    e = engine()
    bare, explicit = exp.run(
        e, ["Harbor", "anime like Harbor"], 2, False, method="hybrid"
    )
    assert bare["query"] == "Harbor"
    assert {**bare, "query": explicit["query"]} == explicit
    e.aliases["harbor"].add(2)
    with pytest.raises(ValueError, match="ambiguous"):
        exp.run(e, ["Harbor"], 2, False, method="hybrid")
