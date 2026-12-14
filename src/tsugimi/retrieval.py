"""Small-corpus reference retrievers for offline comparisons."""

from collections.abc import Sequence
from heapq import nsmallest
from importlib import import_module
from itertools import batched
from math import hypot, isfinite, sumprod
from pathlib import Path
from typing import Protocol

from .contracts import Document, Retriever


class Encoder(Protocol):
    """Paired methods allow different prompts for queries and documents."""

    def encode_documents(self, texts: list[str]) -> list[list[float]]: ...
    def encode_queries(self, texts: list[str]) -> list[list[float]]: ...


class LocalEncoder:
    """Optional Sentence Transformers adapter for an existing local model."""

    def __init__(self, path: Path):
        if not path.is_dir():
            raise FileNotFoundError(path)
        try:
            module = import_module("sentence_transformers")
        except ModuleNotFoundError as exc:
            raise RuntimeError("LocalEncoder requires sentence-transformers") from exc
        self._model = module.SentenceTransformer(
            str(path.resolve()),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
        )

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode_document(
            texts, convert_to_numpy=True, show_progress_bar=False
        ).tolist()

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode_query(
            texts, convert_to_numpy=True, show_progress_bar=False
        ).tolist()


def _validate(query: str, k: int) -> None:
    if not 1 <= len(query.strip()) <= 500 or type(k) is not int or not 1 <= k <= 100:
        raise ValueError("invalid query or limit")


def _unit(vector: Sequence[float], dimension: int | None) -> tuple[float, ...]:
    if dimension is not None and len(vector) != dimension:
        raise ValueError("inconsistent vector dimension")
    norm = hypot(*vector)
    if not isfinite(norm) or norm == 0:
        raise ValueError("expected a finite nonzero vector")
    return tuple(value / norm for value in vector)


class DenseRetriever:
    """Index one eligible document set and score exact cosine in memory."""

    def __init__(
        self, documents: Sequence[Document], encoder: Encoder, *, batch_size: int = 32
    ):
        self._encoder = encoder
        self._dimension: int | None = None
        self._rows: list[tuple[int, str, tuple[float, ...]]] = []
        if len({doc.id for doc in documents}) != len(documents):
            raise ValueError("duplicate document ID")
        eligible = sorted(
            (doc for doc in documents if doc.text.strip()), key=lambda doc: doc.id
        )
        for batch in batched(eligible, batch_size):
            vectors = encoder.encode_documents([doc.text for doc in batch])
            for doc, vector in zip(batch, vectors, strict=True):
                unit = _unit(vector, self._dimension)
                self._dimension = len(unit)
                self._rows.append((doc.id, doc.kind, unit))

    def retrieve(self, query: str, kind: str, k: int) -> list[int]:
        _validate(query, k)
        if not any(kind == "all" or medium == kind for _, medium, _ in self._rows):
            return []
        (vector,) = self._encoder.encode_queries([query])
        unit = _unit(vector, self._dimension)
        # Ascending negative score sorts highest cosine first, then lowest ID.
        scores = (
            (-sumprod(unit, row), work_id)
            for work_id, medium, row in self._rows
            if kind == "all" or medium == kind
        )
        return [work_id for _, work_id in nsmallest(k, scores)]


def _ranked(source: Retriever, query: str, kind: str, limit: int) -> list[int]:
    ids = source.retrieve(query, kind, limit)
    if len(ids) > limit or len(set(ids)) != len(ids):
        raise ValueError("retriever exceeded limit or returned duplicate IDs")
    return ids


class HybridRetriever:
    """Fuse independent rankings with equal-weight reciprocal rank fusion."""

    def __init__(
        self,
        lexical: Retriever,
        dense: Retriever,
        *,
        depth: int = 100,
        offset: int = 60,
    ):
        if type(depth) is not int or not 1 <= depth <= 100:
            raise ValueError("depth must be in 1..100")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer")
        self._channels = lexical, dense
        self._depth = depth
        self._offset = offset

    def retrieve(self, query: str, kind: str, k: int) -> list[int]:
        _validate(query, k)
        scores: dict[int, float] = {}
        for channel in self._channels:
            ids = _ranked(channel, query, kind, self._depth)
            for rank, work_id in enumerate(ids, 1):
                scores[work_id] = scores.get(work_id, 0) + 1 / (self._offset + rank)
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]


class ExactFirstRetriever:
    """Pin verified alias matches for lookup tasks before ranking the rest."""

    def __init__(self, exact: Retriever, candidates: Retriever):
        self._exact = exact
        self._candidates = candidates

    def retrieve(self, query: str, kind: str, k: int) -> list[int]:
        _validate(query, k)
        exact = _ranked(self._exact, query, kind, k)
        if len(exact) == k:
            return exact
        remaining = _ranked(self._candidates, query, kind, k)
        return list(dict.fromkeys(exact + remaining))[:k]
