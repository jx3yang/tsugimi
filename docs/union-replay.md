# Frozen reranking on 120 candidates

M2 · C5, C10–C13 · Development protocol recorded before scoring on 2026-12-16

Hypothesis: adding 20 unique shrunk-cosine families to Hybrid's 100 improves mean family nDCG@10 over adding Hybrid's own next 20 after frozen Jina-MLP reranking. The second comparison uses a popularity-penalized walk. The original 100-candidate Jina-MLP is the incumbent. Measure Recall@10, total pool recall, rank changes, diversity and inference cost separately. Report 10,000 paired request bootstrap resamples (seed 42), 95% percentile intervals and wins, losses and ties. Require a positive lower bound on the primary comparison and check Recall@10 and regressions against the incumbent before considering follow-up. Secondary intervals are exploratory. No automatic promotion.

Freeze [the same 119 development queries](retrieval-methods.md#development-results), the catalog, graph replay, 100-item baseline predictions, tokenizer, Jina release, fusion checkpoints and feature recipe. This is a comparison of retrieval systems feeding the same ranker. Every list preserves the first 100 in order. Audience additions require released or ongoing titles, while Hybrid may include upcoming works. Community suggestions are a historical proxy. This cohort was used to identify promising retrievers. It is unsuitable for confirmation or claims of reader satisfaction.

Before scaling, check all ordered pools, evidence alignment, no truncation, single-block capacity, marker counts, raw tokenizer round-trip, baseline logits and native parity on full-length inputs. Score each complete list once after checks. Recompute metadata IDF per list. Use the original per-checkpoint mean and missing indicator for empty synopses. No collaborative scores enter the MLP. Preserve predictions privately before opening votes. One local GPU, no fitting, no external inference.

## Try a query

Use the [private research setup](ranking-heads.md#experimental-default) with CUDA. The studio and the ordinary CLI defaults are unchanged. The optional pool flag applies to a single unfiltered reference per request. Discovery, multi-title and filtered requests continue to work without it.

```sh
scripts/experiment --compare --pool shrunk "anime like Attack on Titan"
scripts/experiment --compare --pool penalized "anime like Frieren"
scripts/experiment --compare --pool hybrid120 "anime like Frieren"
```

With an expanded list, `--compare` prints the original Hybrid order, `jina-mlp-base` on the original set, and `jina-mlp` after rescoring the complete larger set. A missing neighbor list leaves the original results intact and omits the duplicate baseline. The output reports the actual number added. Use `--json` for ordered local IDs. Omit `--compare` to run only the selected pool.

- `hybrid120` retrieves up to 120 using the existing Hybrid ranker. It checks that the shorter list is a prefix.
- `shrunk` appends up to 20 unique families ranked by cosine of binary audience likes with a small-overlap penalty.
- `penalized` appends up to 20 using the normalized item → viewer → item walk divided by the square root of the destination audience size.

Both collaborative options use a private, precomputed index. Follow [the pinned ratings setup](feedback-sources.md#reproduce-or-check-for-updates) first, then build once in the semantic environment.

```sh
PYTHONPATH=.cache/cf-libs .venv/bin/python -m evals.retrieval.audience_index
```

The builder requires the original ratings to compute shared counts. The runtime reads only ranked local work IDs, catalog and recipe metadata from `.tsugimi/audience-v1.npz`. It checks canonical ID and table digests. Each row contains at most 120 unique eligible families, enough to skip all 100 in the initial pool and still add 20 when available. The 2.3 MiB index has 7,197 supported items. Of these, 6,338 have neighbors meeting the shared-support and eligibility thresholds. Fewer than 20 new families is valid for an interactive search. The fixed benchmark requires all 20.

## Reproduce the locked comparison

Run [graph replay](feedback-sources.md#reproduce-or-check-for-updates) first to produce the pinned candidate file. The GPU replay uses the same input snapshot and fusion files as the existing benchmark. Choose a new private output name for reruns. The second command runs on CPU and rejects incomplete, reordered or misaligned predictions. It reconstructs all fusion outputs before reading evaluation labels.

```sh
umask 077
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
.cache/student-env/bin/python -m training.union_replay .tsugimi/union-v1.jsonl
.cache/student-env/bin/python -m training.union_report .tsugimi/union-v1.jsonl
```

The runner rotates the order of the three methods across queries. Within each prompt the original order is fixed. It compares the native release scores with the low-memory scoring path on the longest prompt of each method. Per-list timing covers Jina scoring including the device-to-host copy, excluding model loading, tokenization, parity checks, retrieval and fusion. The incumbent uses cached logits checked against a fresh fusion pass and a live semantic probe. No timing comparison with the incumbent is implied.
