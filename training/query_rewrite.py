"""Opt-in, local interpretation and Hybrid retrieval for free-form anime requests."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from copy import copy
from dataclasses import asdict, dataclass

from tsugimi.ingest import normalize
from tsugimi.intent import Intent, _facets, parse
from tsugimi.research import Settings

from . import discovery, reference_search
from .supervision import DB, SOURCES, digest

# Rewrite only the semantic evidence. These phrases never enter the facet parser.
_HINTS = (
    (
        r"feels? like home|chill|comfy|co[sz]y|relaxing|unwind|wind down|low stress|soothing|laid[ -]back|peaceful",
        "Gentle, comforting stories with a relaxed pace and low stakes.",
    ),
    (
        r"(?:heart|pulse) racing|adrenaline|exhilarating|edge of my seat",
        "Exciting, intense stories with suspense and high stakes.",
    ),
    (
        r"tearjerker|good cry|make me cry",
        "An emotional story of loss, parting or sacrifice.",
    ),
    (
        r"feels? like family|adopted by a (?:bunch|group) of friends",
        "Friends form close bonds and become a chosen family.",
    ),
)
_NEGATIVE = re.compile(
    r"\b(?:not|no|without|avoid|skip|except|never|nothing|don't|won't|doesn't|isn't|can't|do not|less)\b"
)
_FIGURE = re.compile(
    r"\b(feels?|felt|feeling) like (?=watching\b|home\b|(?:a|an|some|something)\b|family\b|i\b|i['’]|it\b|they\b|a bunch\b|a group\b)"
)
_TIME = re.compile(
    r"\b(?:under|shorter than|less than) (\d+|one|two|an?) (hours?|hrs?|minutes?|mins?)\b"
)


@dataclass(frozen=True)
class Interpretation:
    original: str
    route: str
    intent: Intent
    metadata: tuple[str, ...] = ()
    rewrite: str | None = None
    medium: str | None = None
    seconds_lt: int | None = None

    def accepts(self, work):
        if self.medium and work["format"] != self.medium:
            return False
        if self.seconds_lt is None:
            return True
        duration = work["metadata"].get("duration") or {}
        return (
            duration.get("unit") == "SECONDS"
            and 0 < (duration.get("value") or 0) < self.seconds_lt
        )


def _limits(text):
    format_text = re.sub(
        r"\b(?:making|directing|producing|about) (?:a |an )?(?:movies?|films?)\b",
        "",
        text,
    )
    movie = re.search(r"\b(?:movies?|films?)\b", format_text)
    tv = re.search(r"\btv (?:shows?|series)\b", text)
    times = list(_TIME.finditer(text))
    if times and not (movie or tv):
        raise ValueError("Please specify movie or TV episode for the duration")
    if not (movie or tv):
        return None, None
    if (
        movie
        and tv
        or len(times) > 1
        or re.search(
            r"\b(?:no|not|without|avoid|except) (?:a |any )?(?:movies?|films?|tv)\b",
            text,
        )
    ):
        raise ValueError("Please clarify the required format or duration")
    if not times and re.search(
        r"\b(?:under|shorter than|less than|at most|over|longer than)\s+[^,.]*?\b(?:minutes?|hours?|mins?|hrs?)\b",
        text,
    ):
        raise ValueError("Use a strict upper limit in minutes")
    seconds = None
    if times:
        n, unit = times[0].groups()
        rest = text[: times[0].start()] + " " + text[times[0].end() :]
        if re.search(r"\b(?:minutes?|hours?|mins?|hrs?|half|quarter)\b", rest):
            raise ValueError("Use one duration in minutes")
        if tv and "episode" not in text:
            raise ValueError("Please specify a per-episode duration")
        seconds = (int(n) if n.isdigit() else 2 if n == "two" else 1) * (
            3600 if unit.startswith("h") else 60
        )
    return "MOVIE" if movie else "TV", seconds


def interpret(query, aliases):
    initial = parse(query, aliases)
    if initial.mode == "lookup":
        return Interpretation(query, "reference", initial)
    text = normalize(query).replace("’", "'")
    if re.match(r"^(?:i )?feel like (?!watching\b)", text) and not initial.references:
        preference = text.split("feel like ", 1)[1]
        if _facets(preference)[0] or any(
            re.search(rf"\b(?:{pattern})\b", preference) for pattern, _ in _HINTS
        ):
            text = preference
    # Avoid treating a metaphor as a title cue. Keep any other reference cues.
    # Preserve a resolved multiword title even if it begins with a pronoun.
    if (
        initial.references
        and not initial.unresolved
        and not re.search(
            r"\bfeels? like family(?:[.!?,]|$| (?:but|with|without|except|no|not|avoid)\b)",
            text,
        )
    ):
        return Interpretation(query, "reference", initial)
    if watching := re.search(r"\bfeel like watching (.+)$", text):
        target = parse(watching[1], aliases)
        if target.mode == "lookup":
            return Interpretation(query, "reference", target)
    literal = _FIGURE.sub("as if ", text)
    plan = parse(literal, aliases)
    if plan.mode in {"similar", "lookup"}:
        return Interpretation(
            query,
            "reference" if plan.references and not plan.unresolved else "clarify",
            plan,
        )
    # Mask idioms before deriving structured evidence from the user's words.
    literal = re.sub(r"\b(heart|pulse) racing\b", r"\1 pounding", literal)
    parsed = parse(literal, {})
    terms, excluded = _facets(literal)
    intent = Intent(
        "discover", include=parsed.include, exclude=excluded, any_of=parsed.any_of
    )
    hints = []
    for pattern, hint in _HINTS:
        for match in re.finditer(rf"\b(?:{pattern})\b", text):
            clause = re.split(r"[,;.!?]|\bbut\b", text[: match.start()])[-1]
            if not _NEGATIVE.search(clause):
                hints.append(hint)
                break
    medium, seconds = _limits(literal)
    return Interpretation(
        query,
        "discovery",
        intent,
        tuple(terms),
        " ".join(hints) or None,
        medium,
        seconds,
    )


def retrieve(engine, plan, *, require_synopsis=True):
    if plan.route != "discovery":
        raise ValueError("Expected a discovery plan")
    channel = engine.channel

    def encode(text):
        return reference_search.unit(channel, channel.encoder.encode_queries([text])[0])

    vector = encode(plan.original)
    if plan.rewrite:
        vector = vector + encode(plan.rewrite)
    needs_plot = require_synopsis and not plan.metadata
    if plan.medium or needs_plot:
        engine = copy(engine)
        engine.works = {
            i: w
            for i, w in engine.works.items()
            if plan.accepts(w) and (not needs_plot or w["description"].strip())
        }
    work = {
        "id": -1,
        "title": None,
        "genres": list(plan.metadata),
        "tags": [],
        "description": plan.original,
    }
    p = plan.intent
    return discovery.rank(
        engine, plan.original, work, vector, p.include, p.exclude, p.any_of
    )


def load_engine():
    for path in (DB, DB.with_name("vectors.npz")):
        if digest(path) != SOURCES[path]:
            raise ValueError("Changed input")
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        engine = Settings("hybrid").ranker(db, DB)
    engine.channel.encoder.tokenizer.enable_truncation(max_length=128)
    return engine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queries", nargs="+")
    args = p.parse_args()
    engine = load_engine()
    for query in args.queries:
        try:
            plan = interpret(query, engine.aliases)
            output = asdict(plan)
            if plan.route == "discovery":
                ids = retrieve(engine, plan)["ids"]
                output.update(
                    count=len(ids), titles=[engine.works[i]["title"] for i in ids[:5]]
                )
        except ValueError as exc:
            output = {"original": query, "error": str(exc)}
        print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
