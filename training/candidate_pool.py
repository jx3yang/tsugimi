"""Opt-in local single-title retrieval. Retain all Hybrid candidates."""

from functools import lru_cache
from hashlib import sha256
from zipfile import BadZipFile

from evals.retrieval.audience_index import INDEX, METHODS, RECIPE
from evals.retrieval.expansion import CATALOG
from tsugimi.intent import Intent

OPTIONS = ("hybrid120", *METHODS)
# Hash the ordered local work IDs and matrix, independent of ZIP compression.
TABLES = {
    "shrunk": "0b87a496fcbdfc055165fc41d881f34bb40f6889e1a39952d18de9359ed27d2c",
    "penalized": "b0f12fc386e9f2cbf260fc4e06757a1b06e35d1efe1b11f0f4614ad38139bad9",
}


@lru_cache(maxsize=2)
def neighbors(method):
    import numpy as np

    try:
        with np.load(INDEX, allow_pickle=False) as z:
            if z["catalog"].item() != CATALOG or z["recipe"].item() != RECIPE:
                raise ValueError("Stale index")
            ids = z["ids"]
            table = z[method]
            if (
                ids.ndim != 1
                or table.shape != (len(ids), 120)
                or len(set(ids)) != len(ids)
                or ids.dtype != np.int64
                or table.dtype != np.int64
                or sha256(ids.tobytes() + table.tobytes()).hexdigest() != TABLES[method]
            ):
                raise ValueError("Invalid audience index")
            return dict(zip(ids.tolist(), table, strict=True))
    except (KeyError, ValueError, OSError, EOFError, BadZipFile) as exc:
        raise ValueError(
            "Missing or invalid .tsugimi/audience-v1.npz. See docs/union-replay.md for setup."
        ) from exc


def extend(engine, plan, query, base, method):
    if (
        method not in OPTIONS
        or len(plan.references) != 1
        or plan != Intent("similar", plan.references)
        or plan.suffix
    ):
        raise ValueError("--pool needs one unfiltered title.")
    if method == "hybrid120":
        full = [h["id"] for h in engine._rank(plan, "anime", 120, query)]
        if full[: len(base)] != base:
            raise ValueError("Hybrid prefix changed")
        return full
    seed = plan.references[0]
    seen = {engine.family[i] for i in [seed, *base]}
    result = list(base)
    for raw in neighbors(method).get(seed, ()):
        i = int(raw)
        if not i:
            break
        work = engine.works.get(i)
        if (
            not work
            or work["kind"] != "anime"
            or work["metadata"].get("status") not in {"ONGOING", "FINISHED"}
        ):
            raise ValueError("Ineligible audience candidate")
        if engine.family[i] in seen:
            continue
        seen.add(engine.family[i])
        result.append(i)
        if len(result) == len(base) + 20:
            break
    return result
