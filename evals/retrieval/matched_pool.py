"""Prepare training-only candidate pools using no-synopsis hybrid retrieval."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from tsugimi.intent import canonical as term
from tsugimi.minilm import REVISION, MiniLM
from tsugimi.recommend import Ranker

from .learn import digest
from .matched import canonical, sources
from .matched_pilot import dump


def dense(encoder, texts):
    np = encoder.np
    from textwrap import wrap

    chunks = [
        (i, part) for i, text in enumerate(texts) for part in wrap(text, width=320)
    ]
    result = np.zeros((len(texts), 384), dtype=np.float32)
    texts = [part for _, part in chunks]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
    encoder.tokenizer.no_truncation()
    for start in range(0, len(order), 32):
        batch = order[start : start + 32]
        values = [texts[i] for i in batch]
        if max(len(row.ids) for row in encoder.tokenizer.encode_batch(values)) > 512:
            raise ValueError("Encoder overflow")
        matrix = np.asarray(encoder.encode_documents(values), dtype=np.float32)
        norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError("Invalid embedding")
        for i, vector in zip(batch, matrix / norm, strict=True):
            result[chunks[i][0]] += vector
        if start % 2048 == 0:
            print("encoding", start, len(order), flush=True)
    norm = np.linalg.norm(result, axis=1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError("Empty embedding")
    return result / norm


def document(work):
    return ", ".join([work["title"], *sorted(work["genres"]), *sorted(work["tags"])])


def select(order, ids, family, upcoming, blocked, released):
    """Preserve eligible released siblings even beyond the shortlist."""
    available = []
    future: list[tuple[int, int]] = []
    seen = set(blocked)
    for rank, pos in enumerate(order):
        i = ids[pos]
        key = family[i]
        if key in seen or (i in upcoming and key in released):
            continue
        seen.add(key)
        if i in upcoming:
            if len(future) < 10:
                future.append((rank, i))
        else:
            available.append((rank, i))
        if len(available) == 100:
            break
    if len(available) < 100:
        raise ValueError("Insufficient distinct families")
    for j, (rank, i) in enumerate(future):
        natural = sum(k < rank for k, _ in available)
        available.insert(max(5 + 10 * j, natural), (rank, i))
    return [i for _, i in available[:100]]


def generate(engine, rows):
    np = import_module("numpy")
    encoder = MiniLM(Path(".cache/minilm"))
    ids = sorted(i for i, w in engine.works.items() if w["kind"] == "anime")
    pos = {i: p for p, i in enumerate(ids)}
    vectors = dense(encoder, [document(engine.works[i]) for i in ids])
    phrases = sorted({tuple(r["include"]) for r in rows if not r["references"]})
    queries = dict(
        zip(phrases, dense(encoder, [", ".join(p) for p in phrases]), strict=True)
    )
    prior = np.array([engine.prior[i] for i in ids], dtype=np.float32)
    postings = {}
    for k, items in engine.postings.items():
        keep = [(pos[i], v) for i, v in items if i in pos]
        if keep:
            a, b = zip(*keep, strict=True)
            postings[k] = (np.asarray(a), np.asarray(b, dtype=np.float32))
    facets = {
        k: np.asarray([pos[i] for i in items if i in pos], dtype=np.int64)
        for k, items in engine.by_feature.items()
    }
    released_by_filter = {tuple(r["exclude"]) for r in rows}
    eligible = {
        key: {
            engine.family[i]
            for i in ids
            if i not in engine.upcoming
            and not engine.features[i].intersection(map(term, key))
        }
        for key in released_by_filter
    }
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        q = np.stack(
            [
                vectors[[pos[i] for i in r["references"]]].mean(axis=0)
                if r["references"]
                else queries[tuple(r["include"])]
                for r in batch
            ]
        )
        scores = 0.35 * (q @ vectors.T) + prior
        for row, s in zip(batch, scores, strict=True):
            refs = row["references"]
            blocked = {engine.family[i] for i in refs}
            for i in refs:
                for key, weight in engine.vectors[i].items():
                    indices, values = postings[key]
                    s[indices] += values * (0.65 * weight / len(refs))
            for k in row["include"]:
                s[facets[term(k)]] += 0.65 / len(row["include"])
            for k in row["exclude"]:
                s[facets[term(k)]] = -np.inf
            order = np.argsort(-s, kind="stable")
            order = order[np.isfinite(s[order])]
            choices = select(
                order,
                ids,
                engine.family,
                engine.upcoming,
                blocked,
                eligible[tuple(row["exclude"])],
            )
            yield {"qid": row["qid"], "ids": choices}
        if start % 1024 == 0:
            print("retrieved", start, len(rows), flush=True)


def build(root, data, out):
    code = digest(Path(__file__))
    checks, cases, _ = sources(root)
    report = json.loads((data / "report.json").read_text())
    path = data / "train.jsonl"
    if (
        report["catalog"] != checks["catalog"]
        or digest(path) != report["train.jsonl"]
        or out.exists()
    ):
        raise ValueError("Wrong train snapshot or existing destination")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as con:
        engine = Ranker(con)
    blocked = {engine.family[c["seed"]] for c in cases}
    if (
        len(rows) != 16000
        or len({r["qid"] for r in rows}) != len(rows)
        or any(
            r["split"] != "train"
            or any(engine.family[i] in blocked for i in r["references"])
            for r in rows
        )
    ):
        raise ValueError("Unexpected training references")
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        file = folder / "pools.jsonl"
        with file.open("x") as f:
            for result in generate(engine, rows):
                f.write(canonical(result) + "\n")
        meta = {
            "catalog": checks["catalog"],
            "train": digest(path),
            "pools": digest(file),
            "encoder": REVISION,
            "code": code,
            "categories": Counter(r["category"] for r in rows),
        }
        dump(folder / "manifest.json", meta)
        folder.rename(out)
        print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build(Path(".tsugimi"), args.data, args.out)
