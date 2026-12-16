"""Frozen development snapshot for inference and evaluation."""

import json
from pathlib import Path

from .learn import digest
from .matched import canonical, fingerprint

ROOT = Path(".tsugimi")
INPUT = ROOT / "deep-scale-v1/inputs.jsonl"
DATA = ROOT / "matched-v1"
MANIFEST = "8f6635b69a57a237a98e8f9af04f471cbbc3acc9da2abc6547c77aed1fdc7ba7"
SOURCE = "236a20788aa823e593c47dcbd0d3fbc7c54bf89334784c67bb9d52a6c50c2606"


def packets(data, manifest_digest):
    manifest = data / "manifest.json"
    if digest(manifest) != manifest_digest:
        raise ValueError("Wrong diagnostic manifest")
    for name, expected in json.loads(manifest.read_text())["files"].items():
        if digest(data / name) != expected:
            raise ValueError("Changed diagnostic artifact")
    rows: dict[str, tuple[str, dict[int, str]]] = {}
    with (
        (data / "inputs.jsonl").open() as prompts,
        (data / "private.jsonl").open() as records,
    ):
        for line, rec in zip(prompts, records, strict=True):
            info = json.loads(rec)
            if info["schedule"]:
                continue
            obj = json.loads(line)
            query = canonical({k: obj[k] for k in ("query", "references")})
            previous, docs = rows.setdefault(info["qid"], (query, {}))
            if previous != query:
                raise ValueError("Divergent references")
            for i, c in zip(info["slots"], obj["candidates"], strict=True):
                value = canonical(c)
                if docs.setdefault(i, value) != value:
                    raise ValueError("Conflicting candidate cards")

    return rows


def verify_case(row, query, docs, hashes):
    q = json.loads(query)
    if (
        q["query"] != row["query"]
        or len(q["references"]) != 1
        or set(docs) != set(range(100))
        or len(set(row["ids"])) != 100
    ):
        raise ValueError("Incomplete or mismatched pool")
    items = [docs[i] for i in range(100)]
    for key, card in zip(
        [row["seed"], *row["ids"]], [canonical(q["references"][0]), *items], strict=True
    ):
        if fingerprint(card) != hashes[str(key)]:
            raise ValueError("Wrong reference or candidate")
    return items


def cases():
    if digest(INPUT) != SOURCE:
        raise ValueError("Changed historical pool")
    data = packets(DATA, MANIFEST)
    hashes = json.loads((DATA / "manifest.json").read_text())["cards"]
    rows = [json.loads(s) for s in INPUT.read_text().splitlines()]
    if len(rows) != 119 or len(data) != 119 or set(data) != {r["qid"] for r in rows}:
        raise ValueError("Missing diagnostic request")
    for row in rows:
        qid = row["qid"]
        query, docs = data[qid]
        yield qid, query, verify_case(row, query, docs, hashes)


def genre_text(card):
    return ", ".join(card["genres"]) or card["title"]


def project(q, items, tier):
    if tier == "cards":
        return q, items
    if tier != "genres":
        raise ValueError("Unknown semantic input")
    return genre_text(json.loads(q)["references"][0]), [
        genre_text(json.loads(s)) for s in items
    ]


def evidence(rows, tier):
    return {
        qid: fingerprint(json.dumps(list(project(q, items, tier))))
        for qid, q, items in rows
    }
