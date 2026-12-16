"""Deterministic English query baseline. Keep title text out of facet matching."""

import re
from dataclasses import dataclass, field

from .ingest import normalize


@dataclass(frozen=True)
class Intent:
    mode: str
    references: tuple[int, ...] = ()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    alternatives: bool = False
    any_of: tuple[tuple[str, ...], ...] = ()
    excluded_references: tuple[int, ...] = ()
    suffix: str = field(default="", compare=False)


# Bounded vocabulary avoids interpreting every incidental metadata tag as a
# filter. Longer terms such as "urban fantasy" win over their components.
_TERMS = (
    """
action|adventure|adult cast|anthropomorphic|avant garde|award winning|boys love|
childcare|comedy|combat sports|crime|delinquents|detective|drama|educational|
fantasy|female protagonist|found family|friendship|gag humor|girls love|gore|
gourmet|harem|historical|horror|isekai|iyashikei|josei|kids|magic|male protagonist|
martial arts|mecha|medical|military|music|mystery|mythology|organized crime|
parody|pets|psychological|racing|reincarnation|revenge|reverse harem|romance|
samurai|school|sci-fi|seinen|shoujo|shounen|slice of life|slow-paced|space|sports|
strategy game|super power|supernatural|survival|suspense|team sports|thriller|
time travel|tragedy|urban fantasy|vampire|video game|villainess|violence|war|
workplace|coming of age|dark fantasy|dystopian|ensemble cast|episodic|family friendly
""".strip()
    .replace("\n", "")
    .split("|")
)
_CANONICAL = {
    "shonen": "shounen",
    "shōnen": "shounen",
    "shojo": "shoujo",
    "shōjo": "shoujo",
    "sci fi": "sci-fi",
    "scifi": "sci-fi",
    "science fiction": "sci-fi",
    "science-fiction": "sci-fi",
    "slice-of-life": "slice of life",
    "sport": "sports",
    "time-travel": "time travel",
    "superpowers": "super power",
    "romantic": "romance",
    "slow paced": "slow-paced",
    "female lead": "female protagonist",
    "male lead": "male protagonist",
}
_FACETS = "|".join(
    map(re.escape, sorted([*_TERMS, *_CANONICAL], key=len, reverse=True))
)
_TOKEN = re.compile(
    rf"\b(?:(?P<negative>no|not|without|avoid|excluding|exclude|skip|except|don't want|do not want)"
    rf"|(?P<positive>but|with|including|include|instead)|(?P<soft>less|fewer|more)|(?P<facet>{_FACETS}))\b"
)
_LIKE = re.compile(
    r"\b(?:(?<!would )(?<!'d )like|similar to|resembling|along the lines of|in the vein of|comparable to)\s+"
)
_FILTER = re.compile(
    r"(?:but|with|without|that|except|excluding|exclude|avoid|skip|not|no|less|more|fewer)\b"
)
_SEPARATOR = re.compile(r"\s*(?:[,;&/]|\b(?:and|or)\b)\s*")
_QUOTES = "\"'“”‘’"


def canonical(tag: str) -> str:
    """Map both request vocabulary and metadata into the same facet namespace."""
    value = normalize(tag)
    return _CANONICAL.get(value, value)


def facet_groups(
    text: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """Adjacent positive alternatives form one group. Negatives always exclude."""
    groups: list[list[str]] = []
    negative: list[str] = []
    mode = "positive"
    last = 0
    for token in _TOKEN.finditer(text):
        if token.lastgroup != "facet":
            if token[0] == "more" and token.start() == 0:
                continue
            mode = token.lastgroup or "positive"
            continue
        term = canonical(token.group())
        if mode == "negative":
            negative.append(term)
        elif mode == "positive":
            if groups and text[last : token.start()].strip() == "or":
                groups[-1].append(term)
            else:
                groups.append([term])
        last = token.end()
    required = tuple(dict.fromkeys(g[0] for g in groups if len(g) == 1))
    alternatives = tuple(tuple(dict.fromkeys(g)) for g in groups if len(g) > 1)
    return required, tuple(dict.fromkeys(negative)), alternatives


def _facets(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    required, excluded, groups = facet_groups(text)
    return (*required, *(term for g in groups for term in g)), excluded


def _resolve(text: str, aliases: dict[str, set[int]]) -> int | None:
    key = text
    while key:
        if ids := aliases.get(key) or aliases.get(key.strip(_QUOTES)):
            # A shared alias may span multiple seasons. Callers can supply
            # preferred IDs, otherwise use the lowest ID for reproducibility.
            return min(ids)
        if key[-1] not in "?!., ":
            break
        key = key[:-1]
    return None


def _adjacent(text: str, aliases: dict[str, set[int]]) -> tuple[int, ...]:
    """Segment a space-separated list only if every token belongs to a title."""
    endings: dict[int, tuple[int, ...]] = {len(text) + 1: ()}
    for start in reversed([0, *(m.end() for m in re.finditer(" ", text))]):
        for boundary in tuple(endings):
            # A one-letter component is too weak to infer an implicit list.
            # Exact aliases and explicitly separated titles are handled earlier.
            if boundary - 1 - start <= 1:
                continue
            if (wid := _resolve(text[start : boundary - 1], aliases)) is not None:
                endings[start] = (wid, *endings[boundary])
                break
    return endings.get(0, ())


def _filter_boundary(text: str) -> bool:
    """Bare particles and comparatives can also occur within a title."""
    cue = _FILTER.match(text)
    if not cue:
        return False
    if cue.group() not in {"no", "more", "less", "fewer"}:
        return True
    # A facet word followed by unparsed title text is weak evidence for
    # ending a reference. Preserve the whole span for spelling recovery.
    facet = _TOKEN.match(text, cue.end() + 1)
    if not facet or facet.lastgroup != "facet":
        return False
    tail = text[facet.end() :].strip().rstrip("!?.")
    return not tail or bool(_SEPARATOR.match(tail) or _FILTER.match(tail))


def _references(
    text: str, aliases: dict[str, set[int]]
) -> tuple[tuple[int, ...], tuple[str, ...], str, bool]:
    references: list[int] = []
    alternatives = False
    missing: list[str] = []
    text = re.sub(r"[, ]+please[.!?]*$", "", text)
    while text:
        # Test longest prefixes by hash lookup, independent of catalog size.
        # Try complete aliases before interpreting embedded "and", commas or "no".
        endpoints = [m.start() for m in re.finditer(r"[\s,;&/]+", text)]
        for end in [len(text), *reversed(endpoints)]:
            suffix = text[end:].strip()
            if suffix and not (_SEPARATOR.match(suffix) or _filter_boundary(suffix)):
                continue
            wid = _resolve(text[:end], aliases)
            if wid is not None:
                references.append(wid)
                text = text[end:].strip()
                break
        else:
            if (references or missing) and _filter_boundary(text):
                break
            if ids := _adjacent(text, aliases):
                references.extend(ids)
                text = ""
                break
            boundary = _SEPARATOR.search(text)
            end = boundary.start() if boundary else len(text)
            # Keep preferences after an unknown or shortened alias out of
            # title segmentation. A later retry must still parse the full query.
            qualifier = next(
                (
                    m
                    for m in re.finditer(
                        r"\s+(?:but|without|excluding|exclude|avoid|except|less|fewer|more|no)\b",
                        text[:end],
                    )
                    if _filter_boundary(text[m.start() :].lstrip())
                ),
                None,
            )
            if qualifier:
                end = qualifier.start()
            name = text[:end].strip(" ?!." + _QUOTES)
            if ids := _adjacent(name, aliases):
                references.extend(ids)
            elif name:
                missing.append(name)
            text = text[end:].strip()
            if qualifier:
                break
        if separator := _SEPARATOR.match(text):
            alternatives |= separator.group().strip() == "or"
            text = text[separator.end() :]
            if (
                separator.group().strip() == ","
                and text.startswith(("and ", "or "))
                and not _resolve(text, aliases)
            ):
                alternatives |= text.startswith("or ")
                text = text.split(" ", 1)[1]
    return (
        tuple(dict.fromkeys(references)),
        tuple(dict.fromkeys(missing)),
        text,
        alternatives,
    )


def parse(query: str, aliases: dict[str, set[int]]) -> Intent:
    """Parse a bounded query using normalized title aliases mapped to work IDs."""
    text = normalize(query)
    if not 1 <= len(text) <= 500:
        raise ValueError("invalid query length")
    if (wid := _resolve(text, aliases)) is not None:
        return Intent("lookup", (wid,))
    if cue := _LIKE.search(text):
        references, missing, suffix, alternatives = _references(
            text[cue.end() :], aliases
        )
        include, exclude, groups = facet_groups(text[: cue.start()] + " but " + suffix)
        return Intent(
            "similar",
            references,
            include,
            exclude,
            missing,
            alternatives,
            groups,
            suffix=suffix,
        )
    include, exclude, groups = facet_groups(text)
    if not include and not exclude and not groups:
        return Intent("search")
    # A single incidental tag in a plot description is not a hard preference.
    remainder = _TOKEN.sub(" ", text)
    remainder = re.sub(r"\b(?:and|or|please|only)\b", "", remainder)
    if re.search(r"\w", remainder) and not re.search(
        r"\b(?:animes?|manga|genres?|recommendations?|recommend|shows?|series|tags?)\b",
        text,
    ):
        return Intent("search")
    return Intent("discover", (), include, exclude, any_of=groups)
