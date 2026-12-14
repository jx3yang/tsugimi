import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tsugimi import vectors

np = pytest.importorskip("numpy")


class ExampleEncoder:
    def __init__(self, model):
        self.tokenizer = self

    def enable_truncation(self, **kwargs):
        assert kwargs == {"max_length": 128}

    def encode_documents(self, texts):
        assert 1 <= len(texts) <= 16
        result = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            result[i, len(text)] = 2.0
        return result


@pytest.fixture
def catalog(tmp_path):
    database = tmp_path / "test.sqlite"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE works(id INTEGER PRIMARY KEY,body TEXT)")
        for i in range(1, 40):
            record = {
                "title": "Title",
                "genres": ["Adventure"] if i == 1 else [],
                "description": "x" * i if i > 2 else "",
                "tags": ["tag"] if i == 1 else [],
            }
            db.execute("INSERT INTO works VALUES (?,?)", (i * 10, json.dumps(record)))
    return database


def test_batch_preserves_id_order_and_uses_fallbacks(tmp_path, catalog, monkeypatch):
    monkeypatch.setattr(vectors, "MiniLM", ExampleEncoder)
    target = tmp_path / "test.npz"
    vectors.build(catalog, tmp_path, target, workers=2)
    ids, array = vectors.load(target, catalog)
    assert ids.tolist() == list(range(10, 400, 10))
    assert np.argmax(array, axis=1).tolist() == [
        len("Adventure tag"),
        len("Title"),
        *range(3, 40),
    ]
    assert np.allclose(np.linalg.norm(array, axis=1), 1.0)
    with closing(sqlite3.connect(catalog)) as db, db:
        db.execute("UPDATE works SET body='{}' WHERE id=10")
    with pytest.raises(ValueError, match="Incompatible"):
        vectors.load(target, catalog)


@pytest.mark.parametrize(
    "corruption", ["ids", "norm", "nan", "shape", "revision", "archive"]
)
def test_bad_cache(tmp_path, catalog, monkeypatch, corruption):
    monkeypatch.setattr(vectors, "MiniLM", ExampleEncoder)
    target = tmp_path / "test.npz"
    vectors.build(catalog, tmp_path, target)
    with np.load(target) as archive:
        item = dict(archive)
    if corruption == "ids":
        item["ids"] = item["ids"][::-1]
    if corruption == "norm":
        item["vectors"][0] *= 2
    if corruption == "nan":
        item["vectors"][0, 0] = np.nan
    if corruption == "shape":
        item["vectors"] = item["vectors"][:, :256]
    if corruption == "revision":
        item["recipe"] = "older"
    np.savez(target, **item)
    if corruption == "archive":
        target.write_bytes(target.read_bytes()[:-100])
    with pytest.raises(ValueError):
        vectors.load(target, catalog)


def test_failed_build_leaves_no_artifact(tmp_path, catalog, monkeypatch):
    class Failure(ExampleEncoder):
        def encode_documents(self, texts):
            raise RuntimeError("interrupted")

    monkeypatch.setattr(vectors, "MiniLM", Failure)
    target = tmp_path / "test.npz"
    with pytest.raises(RuntimeError, match="interrupted"):
        vectors.build(catalog, tmp_path, target)
    assert not target.exists()


def test_real_vectors_if_available(tmp_path, catalog):
    model = Path(".cache/minilm")
    if not (model / "model.onnx").exists():
        pytest.skip("pinned local model absent")
    pytest.importorskip("onnxruntime")
    target = tmp_path / "test.npz"
    vectors.build(catalog, model, target)
    assert vectors.load(target, catalog)[1].shape == (39, 384)


def test_reject_existing_cache_and_invalid_workers(tmp_path, catalog):
    target = tmp_path / "existing.npz"
    target.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        vectors.build(catalog, tmp_path, target)
    assert target.read_bytes() == b"preserve"
    with pytest.raises(ValueError):
        vectors.build(catalog, tmp_path, target, workers=5)


@pytest.mark.parametrize("failure", ["empty", "batch", "dimension"])
def test_encoder_validation(tmp_path, catalog, monkeypatch, failure):
    class WrongEncoder(ExampleEncoder):
        def encode_documents(self, texts):
            if failure == "empty":
                return np.zeros((len(texts), 384))
            if failure == "batch":
                return np.ones((1, 384))
            return np.ones((len(texts), 383))

    monkeypatch.setattr(vectors, "MiniLM", WrongEncoder)
    target = tmp_path / "new.npz"
    with pytest.raises(ValueError):
        vectors.build(catalog, tmp_path, target)
    assert not target.exists()
