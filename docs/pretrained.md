# Pretrained rerankers and hybrid scores

These restricted-input runs are historical. Only the verified model assets are shared with the current Jina scorer. See [current ranking design](ranking-heads.md#experimental-default).

M2 · C5 and C10–C13 · 2026-12-15. Replay all 119 single-reference development queries with the same 100 distinct non-seed franchises per query as the [listwise training study](list-mle.md). No fitting, API calls with data or serving changes. The March 2022 [recommendation snapshot](feedback-sources.md) provides incomplete positive labels. Score a family if one title has at least three direct recommendations from the reference. Use the highest log2(1 + votes) gain in each family, global ideal nDCG and all supported families for recall. Average per query. All orders retain 69.04% Recall@100.

## Setup

Use the pinned CUDA environment from scripts/focus setup. Fetch the following immutable checkpoints separately from the offline runs. Each model receives the raw request and JSON cards with title and up to five genres. No reference synopsis or additional candidate evidence. Ties preserve hybrid order. The fixed blend sorts by twice hybrid rank plus model rank.

```sh
.venv/bin/python -m training.ranker_assets jina35 --fetch
.venv/bin/python -m training.ranker_assets qwen4r --fetch
scripts/pretrained-rank jina35 .tsugimi/jina35-v1
scripts/pretrained-rank jina35 .tsugimi/jina35-task 8 --instruct
scripts/pretrained-rank qwen4r .tsugimi/qwen4r-v1 16
.venv/bin/python -m evals.retrieval.pretrained jina35 .tsugimi/jina35-v1
.venv/bin/python -m evals.retrieval.pretrained qwen4r .tsugimi/qwen4r-v1
.venv/bin/python -m evals.retrieval.hybrid_controls
```

Use fresh inference directories. The last three commands replay local scores or components without the GPU. Keep the model cache, inputs, predictions and vote snapshot local. Input and asset digests are checked before comparison. The pinned [Jina implementation](https://huggingface.co/jinaai/jina-reranker-v3.5/blob/e8a93f33f0b22108f8c2364f8484ce3422552fbc/modeling.py) is imported only after verifying its reviewed SHA-256. [Jina v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) uses CC BY-NC 4.0 and this is an offline research experiment. [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) uses Apache-2.0.

## Jina v3.5

This path supplied title cards with limited genres and omitted the resolved reference metadata. Use the [architecture audit](ranker-architecture.md) for interface checks and the [current training and evaluation procedure](ranking-heads.md#jina-synopsis-swap-and-decision) for synopsis scoring. The [retirement record](retired-experiments.md) links the old results.
