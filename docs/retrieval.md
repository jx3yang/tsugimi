# Dense and hybrid reference retrievers

M2 implements [C4 and C5](components/design.md) for offline experiments in [tsugimi.retrieval](../src/tsugimi/retrieval.py). All channels implement the [Retriever protocol](../src/tsugimi/contracts.py). Each call returns distinct work IDs in descending preference order, with the requested medium applied before truncation. Use the same eligible release, permissions, filters and candidate budget across methods.

## Compose a lookup experiment

Given a sequence of eligible Documents, an Encoder instance, a lexical retriever and an exact alias retriever:

```python
from tsugimi.retrieval import DenseRetriever, ExactFirstRetriever, HybridRetriever

dense = DenseRetriever(documents, encoder, batch_size=32)
hybrid = HybridRetriever(lexical, dense, depth=100, offset=60)
lookup = ExactFirstRetriever(exact_aliases, hybrid)
ids = lookup.retrieve("a time loop at sea", kind="manga", k=10)
```

- Supply permitted plot text in Document.text. Dense retrieval omits blank text, so title-only works remain discoverable through other channels. Input IDs must be unique. The encoder gets nonblank text in ascending ID order and returns one finite, nonzero vector per input. Query and document encoders may use distinct prompts but must produce vectors in the same space. Index construction and retrieval use one encoder instance.
- Cosine scoring L2-normalizes both sides and selects the best k results by descending dot product, breaking ties by ascending ID. The in-memory reference uses Python floats. It scans every eligible vector and can return weak or negative matches. No relevance cutoff is implied.
- Hybrid retrieval requests up to depth IDs per channel. A work ranked r, starting at 1, gains 1/(offset+r) from that channel. Ties favor the smaller work ID. Invalid rankings or encoder failures propagate. A channel returning no matches contributes zero. Only the wrapper pins exact matches, so discovery can use the raw candidate channels.
- A consumer supplies trusted kind values and enforces policy eligibility. Both children must apply the same scope. The fusion layer only sees IDs and cannot verify source membership. Query length after trimming must be 1–500 characters and k and depth must be integers in 1–100.

## Optional local weights

LocalEncoder takes a Path to an existing trusted model directory. It expects an independently provisioned sentence-transformers environment supporting encode_document and encode_query. It disables remote code, requests local files only and uses CPU. No model or ML dependencies ship with the default package. Test the adapter with approved pinned weights and record model revision, dependency versions, prompts, input recipe and file digests before evaluating real quality. Rebuild the index after changing weights or text preparation. Dimension checks alone cannot verify compatibility.

Run `uv run python -m pytest -q tests/test_retrieval.py` for deterministic vectors, rank fusion, malformed inputs and mocked model loading. These tests do not measure relevance. Persistent vector artifacts, model provenance checks at serving time and throughput tuning remain separate work.
