from pathlib import Path

import pytest

from tsugimi.catalog import refresh
from tsugimi.ingest import demo
from tsugimi.minilm import MiniLM
from tsugimi.search import SemanticIndex, search


class Example:
    batches = 0

    def encode_documents(self, texts):
        self.batches += 1
        return [[1.0, 0.0] if "railway" in t else [0.0, 1.0] for t in texts]

    def encode_queries(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_semantic_release_and_filters(tmp_path):
    refresh(tmp_path, demo(), "initial")
    encoder = Example()
    index = SemanticIndex(encoder)

    def ask(query, kind="all"):
        return search(tmp_path, query, kind, 1, index=index)

    assert ask("locomotive")["hits"][0]["id"] == 6
    assert ask("locomotive", "manga")["hits"][0]["kind"] == "manga"
    assert ask("Paper Moon")["hits"][0]["match"] == "exact"
    assert ask("!!!")["hits"] == []
    assert encoder.batches == 1
    changed = demo()
    changed[1]["data"]["Page"]["media"].pop()
    refresh(tmp_path, changed, "updated")
    assert ask("locomotive")["hits"][0]["id"] != 6
    assert encoder.batches == 2


def test_invalid_weights(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        MiniLM(tmp_path)


def test_real_model_if_available(tmp_path):
    model = Path(".cache/minilm")
    if not (model / "model.onnx").exists():
        pytest.skip("local MiniLM assets missing")
    pytest.importorskip("onnxruntime")
    encoder = MiniLM(model)
    vectors = encoder.encode_documents(["short", "two words and some extra text"])
    refresh(tmp_path, demo(), "real")
    hits = search(
        tmp_path,
        "plant scientist intercepts mysterious transmissions",
        index=SemanticIndex(encoder),
    )["hits"]
    assert hits[0]["title"] == "Signal Garden"
    assert len(vectors) == 2 and all(len(v) == 384 for v in vectors)


def test_web_and_api_share_index(tmp_path):
    from fastapi.testclient import TestClient

    from tsugimi.web import create_app

    refresh(tmp_path, demo(), "web")
    encoder = Example()
    client = TestClient(create_app(tmp_path, index=SemanticIndex(encoder)))
    assert client.get("/ready").status_code == 200
    response = client.post("/v1/search", json={"query": "locomotive", "k": 1}).json()
    assert response["strategy"] == "hybrid"
    assert response["hits"][0]["id"] == 6
    html = client.post("/", data={"query": "locomotive", "kind": "anime"}).text
    assert html.index(">Night Train<") < html.index(">Glass Harbor<")
    assert encoder.batches == 1
