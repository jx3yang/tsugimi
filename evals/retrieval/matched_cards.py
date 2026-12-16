"""Public F4 without synopsis, shared by references and candidates.

Ratings are Manami arithmetic means out of ten. The optional observation
date describes the catalog snapshot, not the date of individual votes.
Popularity is unavailable in this snapshot.
"""

from datetime import date

_ARRAYS = ("aliases", "genres", "themes", "tags", "studios", "franchise")
_TEXT = ("english_title", "format", "status")
_FIELDS = {*_ARRAYS, *_TEXT, "title", "year", "episodes", "rating", "popularity"}


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _names(value: object) -> list[str]:
    if not isinstance(value, list) or not all(map(_text, value)):
        raise ValueError("expected an array of names")
    return sorted(set(value))


def _validate_rating(rating: object) -> None:
    if not isinstance(rating, dict) or rating.keys() != {
        "value",
        "source",
        "observed_at",
    }:
        raise ValueError("invalid rating fields")
    score = rating["value"]
    if type(score) not in (int, float) or not 0 <= score <= 10:
        raise ValueError("invalid rating")
    if not _text(rating["source"]):
        raise ValueError("missing rating source")
    observed = rating["observed_at"]
    if observed is not None and (
        not isinstance(observed, str)
        or date.fromisoformat(observed).isoformat() != observed
    ):
        raise ValueError("invalid observation date")


def validate_card(value: object) -> dict:
    """Reject noncanonical presentations instead of repairing them."""
    if not isinstance(value, dict) or value.keys() != _FIELDS:
        raise ValueError("invalid matched card fields")
    if not _text(value["title"]):
        raise ValueError("missing title")
    for key in _TEXT:
        if value[key] is not None and not _text(value[key]):
            raise ValueError(f"invalid {key}")
    for key in _ARRAYS:
        if _names(value[key]) != value[key]:
            raise ValueError(f"noncanonical {key}")
    for key in ("year", "episodes"):
        number = value[key]
        if number is not None and (type(number) is not int or number <= 0):
            raise ValueError(f"invalid {key}")
    if value["rating"] is not None:
        _validate_rating(value["rating"])
    if value["popularity"] is not None:
        raise ValueError("no catalog popularity data")
    return value


def card(work: dict, franchise: list[str] | None = None) -> dict:
    """Project a decoded research.sqlite work and optional public family titles."""
    meta = work.get("metadata", {})
    score = meta.get("score", {}).get("arithmeticMean")
    rating = None
    if score is not None:
        rating = {
            "value": score,
            "source": work.get("source"),
            "observed_at": work.get("observed_at"),
        }
    episodes = meta.get("episodes")
    status = meta.get("status")
    return validate_card(
        {
            "title": work.get("title"),
            "english_title": work.get("english_title"),
            "aliases": _names(work.get("aliases", [])),
            "genres": _names(work.get("genres", [])),
            "themes": _names(work.get("themes", [])),
            "tags": _names(work.get("tags", [])),
            "year": work.get("year"),
            "format": None if work.get("format") == "UNKNOWN" else work.get("format"),
            "episodes": None if type(episodes) is int and episodes == 0 else episodes,
            "status": None if status == "UNKNOWN" else status,
            "studios": _names(meta.get("studios", [])),
            "franchise": _names(
                work.get("franchise", []) if franchise is None else franchise
            ),
            "rating": rating,
            "popularity": None,
        }
    )
