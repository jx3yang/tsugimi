"""Experimental title and plot lookup. Similarity is evidence for suggestions only."""

import json
import os
import subprocess
from collections import defaultdict
from copy import copy
from dataclasses import replace
from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path

from tsugimi.channels import SemanticChannel
from tsugimi.franchise import _name, families
from tsugimi.ingest import normalize
from tsugimi.intent import _LIKE, _SEPARATOR, _TOKEN, canonical, facet_groups


def helper(**request):
    # The CUDA environment lacks stdlib zstd and ONNX Runtime.
    result = subprocess.run(
        [".venv/bin/python", "-m", "training.reference_seed"],
        check=False,
        input=json.dumps(request),
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(Path("src").resolve())},
    )
    if result.returncode:
        raise ValueError(
            "Reference lookup failed. "
            + (result.stderr.strip().splitlines() or ["Check local research assets"])[
                -1
            ]
        )
    return json.loads(result.stdout)


def unit(channel, vector):
    np = channel.np
    v = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(v)
    if v.shape != (channel.matrix.shape[1],) or not np.isfinite(norm) or not norm:
        raise ValueError("Invalid reference embedding")
    return v / norm


def suggest(engine, text, k=5, result=None):
    """Keep spelling matches and dense plot hits separate and collapse seasons."""
    channel = engine.channel
    result = result or helper(text=text)
    extra = {int(i): w for i, w in result["extra"].items()}
    v = unit(channel, result["vector"])
    sims = channel.np.einsum("ij,j->i", channel.matrix, v)
    names = {}
    for alias, ids in engine.aliases.items():
        names.setdefault(_name(alias), set()).update(ids)
    scores = dict(zip(channel.ids, sims.tolist(), strict=True))
    for i, w in extra.items():
        scores[i] = w["score"]
        for alias in w["aliases"]:
            names.setdefault(_name(alias), set()).add(i)
    key = _name(text)
    close = sorted(
        (a for a in names if a == key or a.startswith(key + " ")),
        key=lambda a: (len(a), a),
    )
    close.extend(get_close_matches(key, names, n=30, cutoff=0.65))

    def distinct(ids):
        seen = set()
        titles = []
        for i in ids:
            group = extra[i]["family"] if i in extra else engine.family[i]
            if group in seen or (
                i not in extra and not engine.works[i]["description"].strip()
            ):
                continue
            seen.add(group)
            titles.append((extra.get(i) or engine.works[i])["title"])
            if len(titles) == k:
                break
        return titles

    return {
        "spelling": distinct(i for a in close for i in sorted(names[a])),
        "plot": distinct(sorted(scores, key=scores.get, reverse=True)),
    }


def extend(engine, work, vector):
    """Create a query-local view. The seed family is banned by Ranker._rank."""
    i = work["id"]
    if i in engine.works:
        raise ValueError("Reference ID already in catalog")
    local = copy(engine)
    local.works = {**engine.works, i: work}
    local.family = (
        {**engine.family, i: i} if i < 0 else families(list(local.works.values()))
    )
    genres = {canonical(g) for g in work["genres"]}
    features = genres | {canonical(t) for t in work["tags"]}
    local.vectors = {**engine.vectors, i: engine.metadata_vector(features, genres)}
    c = engine.channel
    local.channel = SemanticChannel(
        c.np.asarray([*c.ids, i]), c.np.vstack([c.matrix, unit(c, vector)]), None, {}
    )
    return local


class TitleIndex:
    """Normalized lookup for the immutable catalog. Keep word boundaries for typo checks."""

    def __init__(self, aliases):
        self.names = defaultdict(set)
        self.compact = defaultdict(set)
        self.initial = defaultdict(list)
        self.edges = defaultdict(list)
        for raw, ids in aliases.items():
            if name := _name(raw):
                self.names[name].update(ids)
        for name, ids in self.names.items():
            self.compact[name.replace(" ", "")].update(ids)
            self.initial[name.split()[0]].append(name)
            # One typo cannot disturb both ends of a seven-letter title.
            for edge in {name[:2], name[-2:]}:
                self.edges[len(name), edge].append(name)

    def exact(self, name):
        if name in self.names:
            return self.names[name]
        compact = name.replace(" ", "")
        if len(compact) >= 7:
            return self.compact.get(compact, set())
        if len(compact) >= 3 and all(len(w) == 1 for w in name.split()):
            return self.names.get(compact, set())
        return set()

    def prefix(self, name):
        return {
            i
            for a in self.initial.get(name.split()[0], ())
            if a.startswith(name + " ")
            for i in self.names[a]
        }

    def corrections(self, name):
        if len(name.replace(" ", "")) < 7:
            return set()
        return {
            i
            for size in range(len(name) - 1, len(name) + 2)
            for edge in {name[:2], name[-2:]}
            for a in self.edges.get((size, edge), ())
            if one_typo(name, a)
            for i in self.names[a]
        }


def one_typo(a, b):
    """One letter insert, delete, substitution or adjacent swap in a long title."""
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1 or len(a.replace(" ", "")) < 7:
        return False
    j = 0
    while j < len(a) and a[j] == b[j]:
        j += 1
    if len(a) < len(b):
        return b[j].isalpha() and a[j:] == b[j + 1 :]
    if j == len(a) or not (a[j].isalpha() and b[j].isalpha()):
        return False
    return a[j + 1 :] == b[j + 1 :] or (
        a[j : j + 2] == b[j : j + 2][::-1] and a[j + 2 :] == b[j + 2 :]
    )


@lru_cache(maxsize=1)
def title_index(engine):
    return TitleIndex(engine.aliases)


def exclusions(engine, query, plan):
    """Resolve negative title names in the suffix without treating their words as facets."""
    text = plan.suffix
    excluded = []
    retained = []
    negative = False
    while text:
        token = _TOKEN.match(text)
        if negative:
            if sep := _SEPARATOR.match(text):
                text = text[sep.end() :].strip()
                continue
            # Prefer the longest whole title, even if it contains conjunctions
            # or facet terms. Bare unquoted facets keep their usual meaning.
            boundaries = [m.start() for m in _SEPARATOR.finditer(text)]
            boundaries.extend(
                m.start()
                for m in _TOKEN.finditer(text)
                if m.lastgroup != "facet" and m.start()
            )
            ends = sorted({*boundaries, len(text)}, reverse=True)
            matched = False
            for end in ends:
                term = text[:end].strip(" .,!?")
                if not term or _TOKEN.fullmatch(term):
                    continue
                ids = engine.aliases.get(term.strip('"“”'))
                if ids:
                    if len({engine.family[i] for i in ids}) != 1:
                        raise ValueError(
                            f"Ambiguous title exclusion {term!r}. Try a full title."
                        )
                    excluded.append(min(ids))
                    text = text[end:].strip()
                    matched = True
                    break
            if matched:
                continue
            if not token:
                name = text[: ends[-1]].strip(" .,!?")
                if name and name != "please":
                    raise ValueError(
                        f"Unknown exclusion {name!r}. Try a full catalog title or supported genre."
                    )
                text = text[ends[-1] :].strip()
                continue
        if token:
            if token.lastgroup != "facet":
                negative = token.lastgroup == "negative"
            retained.append(token.group())
            text = text[token.end() :].strip()
        else:
            part, _, text = text.partition(" ")
            retained.append(part)
    if not excluded:
        return plan
    prefix = _LIKE.split(normalize(query), maxsplit=1)[0]
    include, exclude, groups = facet_groups(prefix + " but " + " ".join(retained))
    return replace(
        plan,
        excluded_references=tuple(dict.fromkeys(excluded)),
        include=include,
        exclude=exclude,
        any_of=groups,
    )
