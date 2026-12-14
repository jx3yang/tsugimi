"""Batch build and validate an immutable, private MiniLM research cache."""

import json
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import file_digest
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zipfile import BadZipFile

from .minilm import REVISION, MiniLM

RECIPE = f"{REVISION}:quint8:genres-plot-tags-v1:128:16"


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _read(database: Path):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for i, raw in db.execute("SELECT id,body FROM works ORDER BY id"):
            w = json.loads(raw)
            description = (
                w["description"].strip() or ", ".join(w.get("tags", [])) or w["title"]
            )
            yield i, " ".join([", ".join(w["genres"]), description]).strip()


def build(database: Path, model: Path, destination: Path, workers: int = 1) -> None:
    if not 1 <= workers <= 4:
        raise ValueError("Select one to four workers")
    if destination.exists():
        raise FileExistsError(destination)
    np = import_module("numpy")
    digest = _digest(database)
    rows = list(_read(database))
    ids = np.asarray([i for i, _ in rows], dtype=np.int64)
    vectors = np.empty((len(rows), 384), dtype=np.float32)
    state = threading.local()

    def encode(batch):
        if not hasattr(state, "encoder"):
            state.encoder = MiniLM(model)
            state.encoder.tokenizer.enable_truncation(max_length=128)
        matrix = np.asarray(
            state.encoder.encode_documents([rows[i][1] for i in batch]),
            dtype=np.float32,
        )
        if matrix.shape != (len(batch), 384):
            raise ValueError("Unexpected MiniLM encoding shape")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or not (norms > 0).all():
            raise ValueError("Invalid MiniLM output")
        vectors[batch] = matrix / norms

    order = sorted(range(len(rows)), key=lambda i: len(rows[i][1]), reverse=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        batches = [order[i : i + 16] for i in range(0, len(rows), 16)]
        for n, _ in enumerate(executor.map(encode, batches), 1):
            if n % 64 == 0:
                print(f"{n * 16}/{len(rows)}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent) as f:
        np.savez(f, ids=ids, vectors=vectors, database=digest, recipe=RECIPE)
        f.flush()
        load(Path(f.name), database)
        os.link(f.name, destination)


def load(path: Path, database: Path) -> tuple[Any, Any]:
    np = import_module("numpy")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if (
                archive["database"].item() != _digest(database)
                or archive["recipe"].item() != RECIPE
            ):
                raise ValueError("Incompatible cache")
            ids, vectors = archive["ids"], archive["vectors"]
    except (EOFError, BadZipFile, KeyError, TypeError) as exc:
        raise ValueError("Invalid vector archive") from exc
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        expected = [i for (i,) in db.execute("SELECT id FROM works ORDER BY id")]
    if not expected or ids.dtype != np.int64 or not np.array_equal(ids, expected):
        raise ValueError("Invalid vector IDs")
    if (
        vectors.dtype != np.float32
        or vectors.shape != (len(ids), 384)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError("Invalid vectors")
    return ids, vectors
