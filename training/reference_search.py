"""Experimental title and plot lookup. Similarity is evidence for suggestions only."""

import json
import os
import subprocess
from copy import copy
from difflib import get_close_matches
from pathlib import Path

from tsugimi.channels import SemanticChannel
from tsugimi.franchise import _name, families
from tsugimi.intent import canonical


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
