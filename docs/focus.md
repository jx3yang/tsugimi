# Historical Qwen diagnostics

M2 · C5 and C10–C13. These December 2026 runs used different evidence and output contracts from the [current Jina-MLP default](ranking-heads.md#experimental-default). The score tables have been retired. See the [architecture audit](ranker-architecture.md) before adapting any trainer. Use these commands only to reproduce historical behavior with private artifacts.

## Design

The pilot fitted rank-eight LoRA adapters on the last four MLP down projections of Qwen3-0.6B and Qwen3.5-0.8B. It saw 64 single-reference requests and 64 genre contrasts, each with eight candidates. Inputs were titles and up to five genres, optionally the first 24 words of a synopsis. Restricting next-token logits to A–H or Yes/No can hide incompatible output behavior. The smaller training set, differing input evidence and short excerpts also prevent causal comparisons with the current system.

## Reproduce

Use the [historical student environment](llm-student.md), private teacher export, catalog and ratings snapshots. Create a fresh output directory for each run.

```sh
scripts/focus setup
scripts/focus smoke
d=.tsugimi/focus-v2
.venv/bin/python -m evals.retrieval.focus_data "$d"
for name in q3 q35; do
    scripts/focus "$d" "$name" train
    scripts/focus "$d" "$name" control
    scripts/focus "$d" "$name" predict
    scripts/focus "$d" "$name" point
    scripts/focus "$d" "$name" pointfit train
    scripts/focus "$d" "$name" pointfit predict
done
.venv/bin/python -m evals.retrieval.focus_score "$d" q3 q35 > "$d/results.json"
```

## Recall alongside nDCG · 2026-12-14

The eight-slot experiment left ranks nine and ten fixed. Recall@10 could not change. For the current [candidate diagnostic](ceiling.md), count distinct relevant franchises among all observed families, including those outside the retrieved pool.

## Reranking 100 candidates

The pointwise pilot rescored each candidate independently on 119 frozen single-reference lists. The synopsis pass at this depth was stopped. Reproducing the original lists requires the pinned fit-v2 rankings and community snapshot. The later Jina pipeline still uses the frozen inputs in `.tsugimi/deep-scale-v1`.

### Full teacher pool

Run the short-card experiment from the same base checkpoint. Prepare one eight-candidate list per teacher query. Both epochs use only the query, title and genres. The original pointwise trainer ignores empty evidence fields. Two requests per step give 5,410 steps per epoch, including the last singleton. The run excludes all 1,997 single-title benchmark reference families from training in every role. The 119 development seed families remain unseen. Candidate families may recur, including 680 of the original 1,190 top-ten slots and 7,011 of 11,900 overall. The change in training mix, candidate overlap and evidence means any difference from the pilot cannot be attributed solely to sample size.

```sh
data=.tsugimi/scale-point-v1
out=.tsugimi/deep-scale-v1
.venv/bin/python -m evals.retrieval.scale_point "$data"
.venv/bin/python -m evals.retrieval.deep_rerank "$out"
scripts/scale-point "$data" "$out" > "$data/train.log" 2>&1
```

Read progress from train.log and the final comparison from report.json in the evaluation directory. The runner reuses a completed checkpoint for scoring. Interrupted training before checkpoint creation restarts from the base weights. Keep the private directories out of Git.

### Full-pool results · 2026-12-15

Both epochs completed over 10,819 requests, including just 898 single-reference requests. The adapter was never promoted. Different candidate coverage, evidence and training mix prevent attributing changes to scale alone. The [current comparison](ranking-heads.md#experimental-default) keeps all 100 candidate positions movable.
