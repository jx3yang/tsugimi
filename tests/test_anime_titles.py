from types import SimpleNamespace

import pytest

from training.anime_titles import audience, eligible, run, split


def test_narrative_proxy_keeps_short_tv_and_music_but_excludes_promos():
    w = {"kind": "anime", "tags": ["music"], "format": "TV", "metadata": {}}
    assert eligible(w)
    assert not eligible(dict(w, tags=["promotional"]))
    assert not eligible(dict(w, tags=["recap"]))
    assert not eligible(dict(w, kind="manga"))
    for fmt, minimum in (("MOVIE", 3600), ("ONA", 900)):
        w["format"] = fmt
        w["metadata"] = {}
        assert not eligible(w)
        duration = {"unit": "SECONDS", "value": minimum}
        w["metadata"]["duration"] = duration
        assert eligible(w)
        duration["value"] -= 1
        assert not eligible(w)
        duration.update(unit="MINUTES", value=minimum)
        assert not eligible(w)


def test_stratification_and_training_target_isolation():
    rows = [
        {
            "category": "sports" if i < 6 else "drama",
            "audience": audience(1 if i % 2 else 1000),
            "family": i,
            "labels": [j for j in range(12) if i != j],
        }
        for i in range(12)
    ]
    parts = split(rows, 5)
    assert split(rows[::-1], 5) == parts
    held = {r["family"] for r in parts["eval"]}
    assert len(held) == 5
    assert len(parts["train"]) == 7
    assert len({(r["category"], r["audience"]) for r in parts["eval"]}) == 4
    for row in parts["train"]:
        assert held.isdisjoint([row["family"], *row["labels"]])
    dropped = parts["train"][0]["family"]
    rows[dropped]["labels"] = list(held)
    assert len(split(rows, 5)["train"]) == 6
    with pytest.raises(ValueError, match="independent"):
        split(rows + rows[:1], 5)
    rows[0]["labels"] = [0]
    with pytest.raises(ValueError, match="targets"):
        split(rows, 5)


def test_replay_requires_resolved_reference_unique_families_and_counts_misses():
    ids = list(range(1, 101))
    engine = SimpleNamespace(
        aliases={"example": {101}},
        works=dict.fromkeys(ids),
        family={i: i for i in range(1, 103)},
        _rank=lambda *_: [{"id": i} for i in ids],
    )
    row = {"query": "Anime like Example", "seed": 101, "labels": [102]}

    def replay():
        return next(run(engine, [row]))["metrics"]

    assert replay() == (0, 0, 0)
    row["labels"] = [11]
    assert replay() == (0, 0, 1)
    row["labels"] = [10]
    assert replay()[1:] == (1, 1)
    engine.family[99] = 101
    with pytest.raises(ValueError, match="retrieval"):
        replay()
    engine.aliases.clear()
    with pytest.raises(ValueError, match="seed"):
        replay()


def test_related_family_quarantine_is_bidirectional_and_one_hop_only():
    from training.anime_titles import prune, training_ban

    engine = SimpleNamespace(
        family={1: 1, 2: 1, 3: 3, 4: 4, 5: 5, 6: 4},
        works={
            1: {"metadata": {}},
            2: {"metadata": {"sources": ["held"], "relatedAnime": ["neighbor"]}},
            3: {"metadata": {"relatedAnime": ["held"]}},
            4: {"source_url": "neighbor", "metadata": {"relatedAnime": ["far"]}},
            5: {"metadata": {"sources": ["far"]}},
            6: {"metadata": {}},
        },
    )
    ban = training_ban(engine, {1})
    assert ban == {1, 3, 4}
    assert prune(
        [
            {"family": 3, "labels": [5]},
            {"family": 5, "labels": [3]},
            {"family": 9, "labels": [5, 1, 4]},
        ],
        ban,
    ) == [{"family": 9, "labels": [5]}]
