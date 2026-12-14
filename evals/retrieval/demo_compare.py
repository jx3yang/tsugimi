"""Compare retrieval paths against one isolated, synthetic catalog."""

import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from tsugimi.catalog import refresh
from tsugimi.contracts import Document, Retriever
from tsugimi.ingest import demo, normalize
from tsugimi.minilm import REVISION, MiniLM
from tsugimi.retrieval import (
    DenseRetriever,
    Encoder,
    ExactFirstRetriever,
    HybridRetriever,
    LocalEncoder,
)
from tsugimi.search import LexicalRetriever, snapshot

from .experiment import Case, compare
from .smoke import CASES


def _terms(text: str) -> Counter[str]:
    return Counter(re.findall(r"[^\W_]+", normalize(text)))


class FixtureEncoder:
    """Exercise vector mechanics using term counts, without learned semantics."""

    def __init__(self, texts: list[str]):
        self.vocabulary = sorted({term for text in texts for term in _terms(text)})

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            counts = _terms(text)
            row = [float(counts[t]) for t in self.vocabulary]
            # A query with no known terms is orthogonal to every plot.
            vectors.append([*row, float(not any(row))])
        return vectors

    encode_queries = encode_documents


def build_methods(
    db: sqlite3.Connection, model: Path | None
) -> tuple[list[Document], dict[str, Retriever]]:
    lexical = LexicalRetriever(db)
    exact = LexicalRetriever(db, exact_only=True)
    docs = lexical.documents()
    encoder: Encoder
    if model and (model / "model.onnx").exists():
        encoder = MiniLM(model)
    elif model:
        encoder = LocalEncoder(model)
    else:
        encoder = FixtureEncoder([d.text for d in docs])
    dense = DenseRetriever(docs, encoder)
    methods: dict[str, Retriever] = {
        "lexical": lexical,
        "vector": ExactFirstRetriever(exact, dense),
        "hybrid": ExactFirstRetriever(exact, HybridRetriever(lexical, dense)),
    }
    return docs, methods


PARAPHRASES = [
    ("mail delivered from the future", "all", 2),
    ("mapmaker charts disappearing shores", "all", 3),
    ("siblings exploring deserted train tracks above Earth", "all", 6),
    ("plant scientist intercepts mysterious transmissions", "all", 11),
]


def run(root: Path, model: Path | None = None, *, paraphrases: bool = False) -> dict:
    refresh(root, demo(), "compare")
    with snapshot(root) as (release, db):
        docs, methods = build_methods(db, model)
        cases = [
            Case(
                f"demo-{i}",
                query,
                kind,
                {
                    d.id: 2 if d.id == target else 0
                    for d in docs
                    if kind in ("all", d.kind)
                },
                "smoke",
                task="plot" if paraphrases else "lookup",
            )
            for i, (query, kind, target) in enumerate(
                PARAPHRASES if paraphrases else CASES, 1
            )
        ]
        return {
            "dataset": "fictional-paraphrases" if paraphrases else "fictional-smoke",
            "encoder": f"minilm-q8@{REVISION}"
            if model and (model / "model.onnx").exists()
            else model.name
            if model
            else "fixture-term-counts",
            **compare(cases, methods, docs, release=release),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, help="Optional trusted local model directory"
    )
    parser.add_argument("--paraphrases", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        print(
            json.dumps(
                run(Path(directory), args.model, paraphrases=args.paraphrases), indent=2
            )
        )
