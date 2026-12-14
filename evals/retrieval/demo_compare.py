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
from tsugimi.retrieval import (
    DenseRetriever,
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
    encoder = LocalEncoder(model) if model else FixtureEncoder([d.text for d in docs])
    dense = DenseRetriever(docs, encoder)
    methods: dict[str, Retriever] = {
        "lexical": lexical,
        "vector": ExactFirstRetriever(exact, dense),
        "hybrid": ExactFirstRetriever(exact, HybridRetriever(lexical, dense)),
    }
    return docs, methods


def run(root: Path, model: Path | None = None) -> dict:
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
            )
            for i, (query, kind, target) in enumerate(CASES, 1)
        ]
        return {
            "dataset": "fictional-smoke",
            "encoder": model.name if model else "fixture-term-counts",
            **compare(cases, methods, docs, release=release),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, help="Optional trusted local model directory"
    )
    with TemporaryDirectory() as directory:
        print(json.dumps(run(Path(directory), parser.parse_args().model), indent=2))
