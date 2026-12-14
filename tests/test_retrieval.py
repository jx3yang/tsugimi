import sys
from types import SimpleNamespace

import pytest

from tsugimi.contracts import Document, Retriever
from tsugimi.retrieval import (
    DenseRetriever,
    ExactFirstRetriever,
    HybridRetriever,
    LocalEncoder,
)


class FixtureEncoder:
    def __init__(self):
        self.documents = []
        self.queries = []
        self.vectors = {"north": [0, 1], "east": [20, 0], "west": [-1, -1]}

    def encode_documents(self, texts):
        self.documents.append(texts)
        return [self.vectors[t] for t in texts]

    def encode_queries(self, texts):
        self.queries.append(texts)
        return [[0, 5] for _ in texts]


DOCS = [
    Document(50, "E", "anime", "east"),
    Document(15, "A", "manga", "north"),
    Document(11, "B", "anime", "north"),
    Document(21, "D", "manga", "west"),
    Document(42, "C", "manga", " "),
]


def test_dense_pairs_sorted_rows_batches_excludes_missing_and_filters_first():
    encoder = FixtureEncoder()
    retriever: Retriever = DenseRetriever(DOCS, encoder, batch_size=3)
    assert encoder.documents == [["north", "north", "west"], ["east"]]
    assert retriever.retrieve("up", "all", 100) == [11, 15, 50, 21]
    assert retriever.retrieve("up", "manga", 1) == [15]
    assert encoder.queries == [["up"], ["up"]]


def test_cosine_not_dot_product():
    encoder = FixtureEncoder()
    encoder.vectors["east"] = [20, 10]
    retriever = DenseRetriever(DOCS, encoder)
    assert retriever.retrieve("up", "anime", 1) == [11]


def test_empty_scope_skips_encoder():
    encoder = FixtureEncoder()
    retriever = DenseRetriever([DOCS[-1]], encoder)
    assert retriever.retrieve("up", "all", 10) == []
    assert not encoder.documents and not encoder.queries


def test_reject_duplicate_ids_even_if_title_only():
    with pytest.raises(ValueError, match="duplicate"):
        DenseRetriever([DOCS[-1], DOCS[-1]], FixtureEncoder())


@pytest.mark.parametrize(
    "vector", [[], [0, 0], [0, float("nan")], [float("inf"), 1], [1]]
)
def test_reject_invalid_document_vectors_across_batches(vector):
    encoder = FixtureEncoder()
    encoder.vectors["east"] = vector
    with pytest.raises(ValueError):
        DenseRetriever(DOCS, encoder, batch_size=1)


def test_document_count_must_match_ids():
    encoder = FixtureEncoder()
    encoder.encode_documents = lambda texts: [[0, 1]]
    with pytest.raises(ValueError):
        DenseRetriever(DOCS, encoder)


@pytest.mark.parametrize(
    "vectors", [[], [[0, 1], [0, 1]], [[0]], [[1]], [[0, 0]], [[0, float("nan")]]]
)
def test_reject_invalid_query_vectors(vectors):
    encoder = FixtureEncoder()
    encoder.encode_queries = lambda texts: vectors
    with pytest.raises(ValueError):
        DenseRetriever(DOCS, encoder).retrieve("up", "all", 2)


class Fixed:
    def __init__(self, ids):
        self.ids = ids
        self.calls = []

    def retrieve(self, query, kind, k):
        self.calls.append((query, kind, k))
        return self.ids[:k]


def test_hybrid_collects_deeper_than_return_limit_and_breaks_ties_by_id():
    left = Fixed([70, 25])
    right = Fixed([12, 25])
    model = HybridRetriever(left, right, depth=2)
    assert model.retrieve("story", "manga", 1) == [25]
    assert left.calls == right.calls == [("story", "manga", 2)]
    assert model.retrieve("story", "manga", 10) == [25, 12, 70]


def test_exact_pinning_removes_overlap_and_skips_unneeded_inference():
    candidates = Fixed([9, 1, 8])
    model = ExactFirstRetriever(Fixed([1]), candidates)
    assert model.retrieve("moon", "all", 1) == [1]
    assert candidates.calls == []
    assert model.retrieve("moon", "all", 3) == [1, 9, 8]


def test_reject_corrupt_or_missing_channel():
    with pytest.raises(ValueError):
        HybridRetriever(Fixed([1, 1]), Fixed([])).retrieve("story", "all", 1)
    encoder = FixtureEncoder()
    encoder.encode_queries = lambda texts: [[0, 0]]
    with pytest.raises(ValueError):
        HybridRetriever(Fixed([5]), DenseRetriever(DOCS, encoder)).retrieve(
            "story", "all", 1
        )


@pytest.mark.parametrize(
    "query,k", [(" ", 1), ("story", 0), ("story", 101), ("x" * 501, 1)]
)
def test_invalid_requests_do_not_reach_children(query, k):
    source = Fixed([1])
    with pytest.raises(ValueError):
        HybridRetriever(source, source).retrieve(query, "all", k)
    assert source.calls == []


def test_local_adapter_requires_existing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalEncoder(tmp_path / "missing")


def test_local_adapter_disables_downloads_and_remote_code(tmp_path, monkeypatch):
    def model(path, **kwargs):
        assert path == str(tmp_path)
        assert kwargs == {
            "device": "cpu",
            "local_files_only": True,
            "trust_remote_code": False,
        }
        return SimpleNamespace(
            encode_document=lambda texts, **opts: SimpleNamespace(
                tolist=lambda: [[1, 0]]
            ),
            encode_query=lambda texts, **opts: SimpleNamespace(tolist=lambda: [[0, 1]]),
        )

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=model)
    )
    adapter = LocalEncoder(tmp_path)
    assert adapter.encode_documents(["document"]) == [[1, 0]]
    assert adapter.encode_queries(["query"]) == [[0, 1]]


def test_rrf_offset_changes_top_result():
    left = Fixed([70, 12, 25])
    right = Fixed([88, 15, 25])
    assert HybridRetriever(left, right).retrieve("q", "all", 1) == [25]
    # At offset zero, two third-place scores sum to 2/3, below either first.
    assert HybridRetriever(left, right, offset=0).retrieve("q", "all", 1) == [70]


def test_dense_and_hybrid_reuse_outside_catalog():
    docs = [
        Document(1, "Primer", "book", "east"),
        Document(2, "Atlas", "book", "north"),
    ]
    dense = DenseRetriever(docs, FixtureEncoder())
    assert HybridRetriever(Fixed([]), dense).retrieve("north", "book", 2) == [2, 1]


def test_local_encoder_reports_missing_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(RuntimeError, match="requires sentence-transformers"):
        LocalEncoder(tmp_path)
