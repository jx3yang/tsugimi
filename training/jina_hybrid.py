"""Compare against a hybrid constrained to the same F4 reference and 100 cards."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from evals.retrieval.jina_snapshot import MANIFEST, SOURCE, cases, genre_text
from tsugimi.minilm import REVISION, MiniLM
from tsugimi.recommend import Ranker

from .assets import digest


def vectors(encoder, texts):
    np = encoder.np
    unique = sorted(set(texts))
    result = {}
    for start in range(0, len(unique), 32):
        batch = unique[start : start + 32]
        if any(t.overflowing for t in encoder.tokenizer.encode_batch(batch)):
            raise ValueError("Truncated genre input")
        for text, vec in zip(batch, encoder.encode_documents(batch), strict=True):
            norm = np.linalg.norm(vec)
            if not np.isfinite(norm) or not norm:
                raise ValueError("Invalid genre vector")
            result[text] = np.asarray(vec) / norm
    return result


def components(query, items, dense):
    """Compute IDF within the slate. No catalog or plot lookup."""
    cards = [json.loads(query)["references"][0], *map(json.loads, items)]
    records = []
    for i, card in enumerate(cards):
        value = (card["rating"] or {}).get("value")
        metadata = {"score": {"arithmeticMean": value}, "status": card["status"]}
        records.append((i, json.dumps({**card, "id": i, "metadata": metadata})))
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE works (id INTEGER, body TEXT, kind TEXT)")
        con.executemany("INSERT INTO works VALUES (?,?,'anime')", records)
        engine = Ranker(con)
    ref = dense[genre_text(cards[0])]
    values = []
    for i, card in enumerate(cards[1:], 1):
        overlap = sum(
            v * engine.vectors[i].get(t, 0) for t, v in engine.vectors[0].items()
        )
        cosine = float(dense[genre_text(card)] @ ref)
        values.append(
            {
                "metadata": 0.65 * overlap,
                "embedding": 0.35 * cosine,
                "adjustment": engine.prior[i],
            }
        )
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(cases())
    texts = [
        genre_text(card)
        for _, q, items in rows
        for card in [json.loads(q)["references"][0], *map(json.loads, items)]
    ]
    dense = vectors(MiniLM(Path(".cache/minilm")), texts)
    parts = {qid: components(q, items, dense) for qid, q, items in rows}
    scores = {
        key: [v["metadata"] + v["embedding"] + v["adjustment"] for v in values]
        for key, values in parts.items()
    }
    with args.output.open("x") as f:
        json.dump(
            {
                "input": SOURCE,
                "manifest": MANIFEST,
                "revision": REVISION,
                "code": digest(Path(__file__)),
                "scores": scores,
                "components": parts,
            },
            f,
        )
    print(len(scores), "queries", len(dense), "unique genre strings")


if __name__ == "__main__":
    main()
