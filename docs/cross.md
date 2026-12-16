# Local optional pair reranker

Optional control for the research-search CLI. The current synopsis scorer uses the released Jina model. See [current ranking design](ranking-heads.md#experimental-default).

M2 · C5 and C11. This English MS MARCO passage model is an experimental signal for ordering a short candidate list. It supplies one logit for each query and document pair. It has no catalog access, candidate generation, lookup logic or content policy. Preserve eligibility filters and diversity constraints when consuming scores. Compare relevance on judged requests before enabling it by default.

With the semantic extra installed, run the explicit download once from the project root.

```sh
.venv/bin/python scripts/fetch_cross.py
```

This downloads the [Apache-2.0 model snapshot](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) tokenizer and quantized AVX2 ONNX file under ignored .cache/cross. The [module](../src/tsugimi/cross.py) pins SHA-256 values for both. The downloader verifies any existing file before reusing it. A checksum mismatch aborts. Inference also verifies both files and runs offline with two CPU threads.

```python
from pathlib import Path
from tsugimi.cross import CrossEncoder

model = CrossEncoder(Path(".cache/cross"))
scores = model.score("a girl discovers a time machine", [
    "A chef travels to Paris for a pastry contest.",
    "A girl discovers a time-travel device built by her grandmother.",
])
```

Larger scores rank first. Raw logits can be negative and are uncalibrated across queries. Inputs are tokenized as pairs including segment IDs, with batches of up to eight and a combined limit of 256 tokens. Long documents can lose relevant details. Dynamic quantization can produce slight batch-dependent differences. Keep candidate ordering and batch sizes fixed in comparisons.

Run `.venv/bin/python -m pytest -q tests/test_cross.py`. The pinned model test runs when the local assets and semantic extra are present. A local probe with seven full research synopses placed Death Note first for “a student finds a notebook that can kill people” in about 284 ms after model initialization. This is a functionality example, with no benchmark claim.
