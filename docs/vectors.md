# Offline MiniLM catalog vectors

M2 · C4–C5. With the [private research catalog](mal-bulk.md#build-the-local-research-index), semantic dependencies and [verified MiniLM files](retrieval.md#local-minilm-trial), run the following from the checkout root.

```sh
.venv/bin/python scripts/build_vectors.py .tsugimi/research.sqlite .cache/minilm .tsugimi/vectors.npz --workers 4
```

This is the candidate index for the [experimental ranking default](ranking-heads.md). Jina computes separate synopsis scores on the retrieved pool. The first run builds a local CPU index. A subsequent invocation validates and reuses the cache. Keep the SQLite input immutable for the entire experiment. Use a fresh output filename after changing the database or encoder recipe. The default is one worker. Each worker loads a separate pinned CPU session configured for two inference threads. Four workers are the upper limit. The CLI disables tokenizer parallelism to limit oversubscription.

Each document starts with its genres, then the synopsis. Missing descriptions fall back to tags, then the title. The builder sorts by character length to reduce padding and runs batches of sixteen. MiniLM uses the pinned quantized model and tokenizer with a 128-token limit for document encoding. This bounds compute and may miss story details late in a synopsis. Masked mean pooling and L2 normalization yield 384 float32 coordinates per work. The cache stores every ID once in ascending order, independent of batch completion order. Feed the returned matrix and a normalized query vector into a dot product for cosine similarity. Use the same pinned MiniLM weights for queries.

```python
from pathlib import Path
from tsugimi.vectors import load

ids, matrix = load(Path(".tsugimi/vectors.npz"), Path(".tsugimi/research.sqlite"))
```

The builder checks shape, finite values and vector norms, then verifies a temporary archive before linking it into place. Interrupted runs must restart. An existing destination is never overwritten. Loading verifies the catalog SHA-256, recipe identifier, exact ID alignment, dtypes, dimensions and unit lengths. Use trusted local archives only. The checks detect accidental corruption and stale catalogs. They cannot authenticate a maliciously replaced cache. Keep derived vectors and source data out of version control and away from public serving.

Run `.venv/bin/python -m pytest -q tests/test_vectors.py` with the semantic extra for generation, stale catalog, invalid cache and pinned model coverage. Ranking quality requires separate judged requests.
