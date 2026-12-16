# Dense and hybrid reference retrievers

The lookup retrievers below use rank fusion. For [anime recommendation experiments](ranking-heads.md#experimental-default), hybrid blends similarity scores and supplies up to 100 candidates to Jina-MLP. Run `scripts/experiment --compare "anime like Frieren"` to see both orders.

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

## Local MiniLM trial

The optional semantic extra runs [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) using the quantized AVX2 ONNX export on CPU. Provisioning and runtime both check the pinned SHA-256 digests in [minilm.py](../src/tsugimi/minilm.py). The runtime uses 256-token truncation, attention-masked mean pooling and 384-dimensional vectors normalized by DenseRetriever. Assets stay in ignored storage. Normal startup never downloads them.

Use the [setup instructions](../README.md#local-semantic-search), then run the following from the checkout.

```sh
TSUGIMI_CHECK_SEMANTIC=1 scripts/check
uv run --extra semantic python -m evals.retrieval.demo_compare --model .cache/minilm --paraphrases
```

The default scripts/check verifies the lightweight install and skips the model-specific test when the runtime or assets are absent. Re-enable the extra after switching profiles.

Four synthetic plot paraphrases on five fictional works yielded the following results on 2026-12-14. Each query has one intended answer. Only four works have descriptions.

| Method | Hit@1 | nDCG@10 |
|---|---:|---:|
| Lexical | 0.25 | 0.375 |
| MiniLM | 1.00 | 1.00 |
| Hybrid | 1.00 | 1.00 |

These examples verify semantic matching on controlled inputs. They cannot establish relevance on the target catalog, compare model families or calibrate a no-match threshold. Hybrid search can return weak neighbors even for unrelated queries. Exact aliases retain precedence. Title-only records remain eligible for lexical lookup. The web process caches the dense index by release and rebuilds it after a refresh. CLI invocations encode the corpus afresh. Persisted indexes, multilingual coverage and larger-scale latency tests remain open.

## Recommendation ranking

The [parser](../src/tsugimi/intent.py) recognizes English similarity cues, multiple titles, positive facets and explicit exclusions. It prefers complete aliases and resolves ambiguous aliases to the lowest matching work ID. Review this tie break when adding sources. Unknown references return an empty result with unresolved text. Exact title and unstructured plot queries keep their existing lexical or optional hybrid path. Soft phrases such as “less violence” are not enforced. Recognized positive facets are conjunctive.

The [ranker](../src/tsugimi/recommend.py) uses an inverted index over normalized genres and tags. Each feature gets a weight of min(3.5, 1 + ln((N+1)/(df+1))). Genres receive a factor of three. A short exclusion list removes production and award metadata from similarity scoring. Normalize each work vector to unit length and average references for blended requests. The experimental CLI uses the strongest per-reference hybrid score for [alternatives](ranking-heads.md#multiple-references). A candidate’s dot product is its mean cosine similarity to the references. Pure genre discovery starts at zero. Filter by medium, require all included facets and drop excluded facets before truncation. Absence of a source tag is weak evidence, especially for sensitive content.

A rating prior adds up to 0.11. Specials and likely sequels lose 0.09, and works later than the first TV entry in their family lose 0.045. The [family heuristic](../src/tsugimi/franchise.py) uses sequel suffixes, aliases and corroborated relation links. Crossover titles can attach to one family. Exclude every resolved reference family and keep one result per remaining family, preferring an available entry. Break ties by ascending ID. Shared traits explain feature overlap, not causation or suitability. These weights are initial engineering choices awaiting human evaluation.

At retrieval time, keep the top scoring upcoming candidate eligible after five available results in the first ten. Additional upcoming slots open at ranks 16, 26 and so on. A preview must still beat the cutoff. Short lists may append one preview after exhausting available candidates. A direct title lookup bypasses the recommendation quota. Upcoming status comes from the snapshot and may become stale. The UI labels previews and the JSON hit carries upcoming=true. Scores precede placement, so rank is authoritative. Experimental Jina-MLP can move preview slots when sorting the retrieved pool.

One CLI recommendation rebuilds the in-memory index. The benchmark reuses a ranker per worker. Large interactive catalogs will need a cache keyed by immutable release before deployment. The current serving pilot lacks full release metadata. Keep unclassified research data out of public serving.
