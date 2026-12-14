from tsugimi.franchise import families


def work(i, title, aliases=(), related=()):
    return {
        "id": i,
        "title": title,
        "aliases": list(aliases),
        "metadata": {
            "sources": [f"https://anilist.co/anime/{i}"],
            "relatedAnime": [f"https://anilist.co/anime/{k}" for k in related],
        },
    }


def test_multilingual_spinoffs_and_seasons_share_a_family():
    rows = [
        work(3, "Hoshizora", ["Starry Sky"]),
        work(8, "Starry Sky Season 2"),
        work(5, "Starry Sky Movie 1: Arrival", related=[3]),
        work(9, "A Fresh Start", ["Hoshizora: Annals"], [5, 3]),
    ]
    assert families(rows) == families(rows[::-1]) == dict.fromkeys([3, 5, 8, 9], 3)


def test_crossover_and_related_references_never_bridge_unrelated_series():
    rows = [
        work(1, "Moon Runner", ["MR"], [2, 3]),
        work(2, "Moon River", ["MR"], [1, 3]),
        work(3, "Moon Runner x Moon River", ["Moon River x Moon Runner"]),
        work(4, "Moon Runner Season 2"),
        work(5, "Unrelated", ["Moon Runner"]),
    ]
    groups = families(rows)
    assert groups[1] == groups[4]
    assert len({groups[1], groups[2], groups[5]}) == 3


def test_provider_namespaces_and_missing_metadata():
    a = work(1, "Crystal Knights", related=[2])
    b = work(2, "Crystal Knights Reborn")
    b["metadata"]["sources"] = ["https://myanimelist.net/anime/2"]
    assert families([a, b, {"id": 3, "title": "Air"}]) == {1: 1, 2: 2, 3: 3}
    assert families([]) == {}


def test_literal_x_has_seasons_too():
    rows = [work(1, "Dog x Cat"), work(2, "Dog x Cat Season 2"), work(3, "Dog x Bear")]
    assert families(rows) == {1: 1, 2: 1, 3: 3}


def test_translated_crossover_alias_cannot_merge_families():
    rows = [
        work(1, "Detective Blue"),
        work(2, "Detective Orange"),
        work(
            3, "Detective Blue Special", ["Detective Orange x Detective Blue"], [1, 2]
        ),
    ]
    assert families(rows)[1] != families(rows)[2]
