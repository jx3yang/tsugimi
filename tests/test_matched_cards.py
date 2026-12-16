import json

import pytest

from evals.retrieval.matched_cards import card, validate_card


def test_catalog_projection():
    work = {
        "id": 8,
        "title": "Wave",
        "aliases": ["海", "Blue", "Blue"],
        "genres": ["Adventure"],
        "tags": ["ocean"],
        "year": 2001,
        "format": "TV",
        "source": "Manami sample",
        "observed_at": "2026-12-14",
        "metadata": {
            "episodes": 12,
            "status": "FINISHED",
            "studios": ["Studio"],
            "score": {"arithmeticMean": 7.4, "median": 7},
            "relatedAnime": ["url"],
        },
        "mal_rating": "PG",
        "description": "hidden",
        "grade": 4,
        "rank": 1,
    }
    expected = {
        "title": "Wave",
        "english_title": None,
        "aliases": ["Blue", "海"],
        "genres": ["Adventure"],
        "themes": [],
        "tags": ["ocean"],
        "year": 2001,
        "format": "TV",
        "episodes": 12,
        "status": "FINISHED",
        "studios": ["Studio"],
        "franchise": ["Sea", "Wave"],
        "rating": {
            "value": 7.4,
            "source": "Manami sample",
            "observed_at": "2026-12-14",
        },
        "popularity": None,
    }
    result = card(work, ["Wave", "Sea"])
    assert result == expected == card(dict(work, franchise=["Sea", "Wave"]))
    assert validate_card(json.loads(json.dumps(result))) == expected
    for key in result:
        with pytest.raises(ValueError):
            validate_card({k: v for k, v in result.items() if k != key})


def test_unknowns():
    assert card(
        {
            "title": "Sea",
            "format": "UNKNOWN",
            "mal_rating": "PG",
            "metadata": {"episodes": 0, "status": "UNKNOWN", "score": {"median": 8}},
        }
    ) == {
        "title": "Sea",
        "english_title": None,
        "aliases": [],
        "genres": [],
        "themes": [],
        "tags": [],
        "year": None,
        "format": None,
        "episodes": None,
        "status": None,
        "studios": [],
        "franchise": [],
        "rating": None,
        "popularity": None,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"votes": 2},
        {"title": " "},
        {"genres": ["A", "A"]},
        {"aliases": ["B", "A"]},
        {"episodes": True},
        {"year": 2000.0},
        {"tags": [{"grade": 1}]},
        {"franchise": [9]},
        {"rating": 8},
        {"popularity": 1},
        *[
            {"rating": {"value": 7.5, "source": "Source", "observed_at": None, **extra}}
            for extra in (
                {"value": float("nan")},
                {"value": 11},
                {"value": True},
                {"grade": 2},
                {"observed_at": "2026-02-30"},
                {"source": None},
            )
        ],
    ],
)
def test_reject_invalid_card(change):
    with pytest.raises(ValueError):
        validate_card({**card({"title": "Sea"}), **change})
