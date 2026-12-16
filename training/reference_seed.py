"""Local reference lookup in the Python 3.14 archive and MiniLM environment."""

import json
import sys
from collections import Counter
from pathlib import Path

from tsugimi.coverage import _ANILIST, _EXCLUDED_TAGS, _project, _Row
from tsugimi.enrichment import enrich
from tsugimi.franchise import _name, families
from tsugimi.ingest import normalize
from tsugimi.manami import read_archive
from tsugimi.minilm import MiniLM


def references(data, path):
    """A conservative exception for query inputs only. Preserve all ID checks."""
    counts = Counter()
    matches = []
    for item in data["data"]:
        keys = {
            int(m[1]) for s in item.get("sources", []) if (m := _ANILIST.fullmatch(s))
        }
        counts.update(keys)
        if len(keys) != 1 or "ecchi" not in item.get("tags", []):
            continue
        row = _Row.model_validate(item)
        tags = {normalize(t) for t in row.tags}
        if row.isAdult or tags & _EXCLUDED_TAGS != {"ecchi"}:
            continue
        key = keys.pop()
        work = _project(row, key, sorted(tags - {"ecchi"}))
        work["metadata"] = {k: item.get(k, []) for k in ("sources", "relatedAnime")}
        matches.append(work)
    works = [w for w in matches if counts[w["anilist_id"]] == 1]
    if works:
        enrich(works, data, path)
    return [
        w
        for w in works
        if w["description"]
        and (w.get("mal_rating") or "").startswith(("PG-13 - ", "PG - ", "G - "))
    ]


def document(work):
    return " ".join([", ".join(work["genres"]), work["description"]]).strip()


def identify(works, names):
    for name in names:
        matches = [w for w in works if name in map(_name, w["aliases"])]
        if not matches:
            continue
        if len(matches) > 1 and (
            len(set(families(matches).values())) != 1
            or any(w["format"] != "TV" or not w["year"] for w in matches)
            or len({w["year"] for w in matches}) != len(matches)
        ):
            raise ValueError("Ambiguous reference. Try a specific season title.")
        return min(matches, key=lambda w: w["year"] or 9999)
    return None


def lookup(text, names=(), suggest=True, encode_only=False):
    if encode_only:
        model = MiniLM(Path(".cache/minilm"))
        model.tokenizer.enable_truncation(max_length=128)
        return {"vector": model.encode_queries([text])[0]}
    works = references(
        read_archive(Path(".cache/manami.json.zst")),
        Path(".cache/anime-dataset-2026.csv"),
    )
    work = identify(works, names)
    if not work and not suggest:
        return {}
    model = MiniLM(Path(".cache/minilm"))
    model.tokenizer.enable_truncation(max_length=128)
    if work:
        return {"work": work, "vector": model.encode_documents([document(work)])[0]}
    np = model.np
    v = np.asarray(model.encode_queries([text])[0], dtype=np.float32)
    scores = {}
    groups = families(works)
    for start in range(0, len(works), 16):
        batch = works[start : start + 16]
        matrix = np.asarray(
            model.encode_documents([document(w) for w in batch]), dtype=np.float32
        )
        cos = (matrix @ v) / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(v))
        for w, score in zip(batch, cos.tolist(), strict=True):
            scores[w["id"]] = {
                "title": w["title"],
                "aliases": w["aliases"],
                "family": groups[w["id"]],
                "score": score,
            }
    return {"vector": v.tolist(), "extra": scores}


if __name__ == "__main__":
    print(json.dumps(lookup(**json.load(sys.stdin)), allow_nan=False))
