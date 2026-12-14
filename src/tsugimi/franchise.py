"""Conservative local franchise grouping for recommendation exclusions."""

import re
from collections import defaultdict

from .ingest import normalize

_WORDS = re.compile(r"[^\W_]+")
_SUFFIX = re.compile(
    r" (?:s\d+|(?:\d+(?:st|nd|rd|th) )?season(?: \d+)?|part \d+|"
    r"movie(?: \d+)?|ova|oad|specials?)(?: |$)"
)
_CROSSOVER = re.compile(r"\s+x\s+|×|\b(?:crossover|collab(?:oration)?)\b")


def _name(value: str) -> str:
    return " ".join(_WORDS.findall(normalize(value)))


def _prefixes(names: set[str]) -> set[str]:
    prefixes = set()
    for name in names:
        words = name.split()
        if len(words) >= 3 and words[1] == "x":
            prefixes.add(" ".join(words[:3]))
        if words and len(words[0]) >= 6:
            prefixes.add(words[0])
        if len(words) >= 2:
            pair = " ".join(words[:2])
            if len(pair) >= 6:
                prefixes.add(pair)
    return prefixes


def families(works: list[dict]) -> dict[int, int]:
    """Return the minimum work ID in each inferred group. IDs are snapshot-local."""
    parent = {w["id"]: w["id"] for w in works}

    def root(i: int) -> int:
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a: int, b: int) -> None:
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    owners: dict[str, set[int]] = defaultdict(set)
    titles: dict[str, set[int]] = defaultdict(set)
    all_names: dict[str, set[int]] = defaultdict(set)
    stems: dict[str, set[int]] = defaultdict(set)
    evidence = {}
    crossovers = {}
    for w in works:
        i = w["id"]
        meta = w.get("metadata", {})
        for url in meta.get("sources", []):
            owners[url].add(i)
        if w.get("source_url"):
            owners[w["source_url"]].add(i)
        name = _name(w["title"])
        titles[name].add(i)
        aliases = {_name(a) for a in w.get("aliases", ())}
        aliases.add(name)
        if _CROSSOVER.search(normalize(w["title"])) or any(" x " in a for a in aliases):
            crossovers[i] = tuple(name.split()[:3])
            right = {a.split(" x ", 1)[1] for a in aliases if " x " in a}
        else:
            right = set()
        evidence[i] = _prefixes(aliases | right)
        for alias in aliases:
            all_names[alias].add(i)
            if match := _SUFFIX.search(alias):
                stem = alias[: match.start()]
                if len(stem) >= 5:
                    stems[stem].add(i)

    # Requiring a unique anchor avoids treating a shared translated title as
    # proof of identity. Bare alias collisions never create an edge.
    edges: set[tuple[int, int]] = set()
    for stem, members in stems.items():
        anchors = titles.get(stem) or all_names.get(stem, set())
        if len(anchors) == 1:
            anchor = next(iter(anchors))
            edges.update((i, anchor) for i in members)
    for w in works:
        i = w["id"]
        for url in w.get("metadata", {}).get("relatedAnime", []):
            if len(owners.get(url, ())) == 1:
                j = next(iter(owners[url]))
                if evidence[i] & evidence[j]:
                    edges.add((i, j))

    # A collaboration may touch several series. Attach it to at most one
    # established family so it cannot connect the parent series.
    pending: dict[int, set[int]] = defaultdict(set)
    for i, j in edges:
        if i in crossovers and j in crossovers:
            # A literal "x" can be part of a recurring title.
            if crossovers[i] == crossovers[j] and "x" in crossovers[i]:
                join(i, j)
            continue
        if i in crossovers:
            pending[i].add(j)
        elif j in crossovers:
            pending[j].add(i)
        else:
            join(i, j)
    choices: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, candidates in pending.items():
        choices[root(i)].extend(
            (-len(evidence[i] & evidence[j]), j) for j in candidates
        )
    for i, options in choices.items():
        join(i, min(options)[1])
    return {i: root(i) for i in parent}
