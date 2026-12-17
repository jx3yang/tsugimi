"""Experimental free-text transfer of the existing two-head rankers."""

import re

from tsugimi.ingest import normalize
from tsugimi.intent import Intent, _facets, parse

from . import reference_search

_CALM = re.compile(
    r"\b(?:chill|comfy|co[sz]y|relaxing|soothing|laid[ -]back|peaceful)\b"
)


def profile(query):
    text = normalize(query)
    parsed = parse(query, {})
    include = parsed.include
    raw_terms, exclude = _facets(text)
    expanded, negatives = _facets(_CALM.sub("iyashikei", text))
    genres = list(dict.fromkeys(raw_terms))
    prompt = query.strip()
    if "iyashikei" in expanded and "iyashikei" not in negatives:
        genres = list(dict.fromkeys([*genres, "iyashikei", "slice of life"]))
        prompt += "\nRelaxing, comforting stories with a gentle pace and peaceful everyday moments."
    genres = [g for g in genres if g not in negatives]
    return (
        {"genres": genres, "tags": [], "description": prompt},
        include,
        tuple(dict.fromkeys([*exclude, *negatives])),
    )


def coverage(features, requested):
    """Recall of the user's requested attributes, independent of catalog detail."""
    return len(features.intersection(requested)) / len(requested) if requested else 0.0


def retrieve(engine, query, key):
    work, include, exclude = profile(query)
    work.update(id=key, title=None)
    vector = reference_search.helper(encode_only=True, text=work["description"])[
        "vector"
    ]
    return rank(engine, query, work, vector, include, exclude, parse(query, {}).any_of)


def rank(engine, query, work, vector, include, exclude, any_of):
    """Rank a virtual reference using only the separately parsed constraints."""
    key = work["id"]
    local = reference_search.extend(engine, work, vector)
    # Each requested term contributes 1 / n once. Keep the baseline dense
    # channel, blend, quality prior and family selection intact.
    requested = work["genres"]
    local.vectors[key] = {t: 1 / len(requested) for t in requested}
    local.postings = {
        t: [(i, 1.0) for i in engine.by_feature.get(t, ())] for t in requested
    }
    plan = Intent("similar", (key,), include, exclude, any_of=any_of)
    hits = local._rank(plan, "anime", 100, query)
    ids = [h["id"] for h in hits]
    if not ids:
        raise ValueError("No matches for these filters. Try fewer constraints.")
    if key in ids or len({engine.family[i] for i in ids}) != len(ids):
        raise ValueError("Invalid discovery candidates")
    return {
        "query": query,
        "seed": key,
        "ids": ids,
        "reference_work": work,
        "discovery": {
            "prompt": work["description"],
            "metadata": work["genres"],
            "include": include,
            "exclude": exclude,
            "any_of": plan.any_of,
        },
    }
