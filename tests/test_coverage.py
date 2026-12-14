"""Local metadata projection must never grant publication eligibility."""

import pytest

from tsugimi.coverage import select
from tsugimi.manami import LICENSE, SOURCE


def row(i=1, **extra):
    return {
        "sources": [f"https://anilist.co/anime/{i}"],
        "title": "Blue Wave",
        "tags": ["Water", "Adult cast", "water"],
        "synonyms": ["WAVE", "blue wave", "  "],
        "animeSeason": {"year": 2000},
        "type": "TV",
        **extra,
    }


def test_project_unknown_and_deterministic():
    rows = [row(8, animeSeason={}, tags=[]), row(1)]
    records, counts = select({"data": rows})
    assert select({"data": rows[::-1]}) == (records, counts)
    assert [work["id"] for work in records] == [2, 16]
    assert records[1]["year"] is None
    work = records[0]
    assert work["aliases"] == ["blue wave", "wave"]
    assert work["tags"] == ["adult cast", "water"]
    assert work["genres"] == []
    assert work["title"] == "Blue Wave"
    assert work["metadata"]["animeSeason"] == {"year": 2000}
    assert work["classification"] == "unknown"
    assert work["scope"] == "local-research"
    assert work["description"] == ""
    assert work["anilist_id"] == 1
    assert work["year"] == 2000 and work["format"] == "TV"
    assert work["source_url"] == "https://anilist.co/anime/1"
    assert work["license_url"] == LICENSE and work["source"] == SOURCE
    assert counts["scanned"] == counts["selected"] == counts["anilist_linked"] == 2


def test_quarantine_collisions_and_reconcile():
    rows = [
        row(1),
        row(1, tags=["HENTAI"]),
        row(2),
        row(sources=["https://anilist.co/anime/2", "https://anilist.co/anime/3"]),
        row(4, sources=["https://anilist.co/manga/4"]),
        row(5, title=" "),
        row(6, tags=["adult audience only"]),
        row(7, sources=["https://anilist.co/anime/7"] * 2),
    ]
    records, counts = select({"data": rows})
    assert [r["anilist_id"] for r in records] == [7]
    assert (
        counts["scanned"]
        == len(rows)
        == counts["selected"] + sum(counts["excluded"].values())
    )
    assert counts["anilist_linked"] == 7
    assert counts["excluded"] == {
        "duplicate_id": 3,
        "ambiguous_id": 1,
        "unlinked": 1,
        "invalid": 1,
        "adult_signal": 1,
    }


@pytest.mark.parametrize(
    "extra",
    [
        {"isAdult": True},
        {"tags": ["  Hentai  "]},
        {"tags": ["18+"]},
        {"tags": ["pornography"]},
        {"tags": ["borderline porn"]},
        {"tags": ["Ecchi"]},
        {"tags": ["erotica"]},
        {"tags": [None]},
        {"tags": "Drama"},
        {"animeSeason": {"year": True}},
        {"sources": [12]},
        {"sources": ["https://anilist.co/anime/123?spoof"]},
        {"sources": ["https://anilist.co/anime/2147483648"]},
    ],
)
def test_reject_ineligible_or_malformed(extra):
    records, counts = select({"data": [row(**extra)]})
    assert not records
    assert sum(counts["excluded"].values()) == 1


@pytest.mark.parametrize("source", [{}, {"data": None}, {"data": "broken"}])
def test_bad_envelope_fails(source):
    with pytest.raises(TypeError):
        select(source)


def test_malformed_row_cannot_hide_duplicate_claim():
    records, counts = select(
        {"data": [row(1), row(sources=["https://anilist.co/anime/1", None])]}
    )
    assert not records
    assert counts["excluded"] == {"invalid": 1, "duplicate_id": 1}
