# Additional single-reference development queries

**Deferred stress test.** See the [media backlog](backlog.md). These 166 references are outside the current narrative series and feature-film benchmark.

M2 · C5, C10–C13 · Protocol registered before scoring. The original 119 graded cases remain fixed. No new family with a qualifying graded edge survives the strict exclusions below. Use the separate 2025 MAL suggestion snapshot for a binary development benchmark. Never combine its scores with the graded benchmark.

Exclude the original 119 references, validation and test references, all 6,400 training reference families and every candidate family in the six [supervision partitions](supervision.md) from seed selection. Remove reserved targets from labels. Use the smallest plotted eligible work ID with at least one remaining suggested family per new family. Keep all cases even when no suggested family enters the top 100. Generate a resolved single-title query per seed. Measure ranking after reference resolution. Keep the usual Hybrid eligibility rules, candidate order and franchise exclusions.

Compare the existing three-head ensembles on identical 100-item lists. Change the projector and its corresponding fitted fusion checkpoints together. No updates to weights. Include metadata with audience as a control and the original retrieval order. Primary endpoint is tuned minus frozen family nDCG@10 with unit gain for each suggested family. Secondary endpoints are Recall@10 and Recall@100 against all eligible suggested families. Use 10,000 paired bootstrap draws with seed 42. Require positive lower nDCG bound and no mean recall decline to claim improvement. No equivalence margin was specified. Stop for list or checkpoint mismatch, parity failure, or failed independent reproduction. Budget one local GPU, one extraction per list plus parity probes, no external calls. This is a sparse, same-platform development sample with prior data exploration. Human preferences remain unverified.

## Results

The [frozen selection](https://github.com/jx3yang/tsugimi/commit/3ede7bd) yielded 166 previously unused reference families with 291 directed suggestions in aggregate. Only eight have at least five suggested families. The source provides no vote counts. The standard Hybrid pool of 100 had **no suggested family for 114 of 166 queries**. All misses count as zero. Reordering cannot fix those cases. Only 52 queries could distinguish the rerankers.

| Method | Binary nDCG@10 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: |
| Hybrid | 0.04795 | 7.42% | 23.86% |
| Metadata and audience | 0.06150 | 9.83% | 23.86% |
| Metadata, audience and frozen Jina | 0.07173 | 10.81% | 23.86% |
| Metadata, audience and tuned Jina | 0.06721 | 11.52% | 23.86% |

Tuned minus frozen gave −0.00452 nDCG (paired 95% interval −0.01371 to +0.00495, five wins, 13 losses, 148 ties) and +0.70 recall points (−0.50 to +2.31, three wins, one loss, 162 ties). Neither improvement nor equivalence is established. Prioritize candidate coverage and more complete judgments for these references. The [independent audit](../evals/retrieval/swarm_audit_binary.py) reconstructed the list selection, all 16,600 candidate positions and all 49,800 reranking scores.

Seven references shared synopsis text with a candidate. The initial prompt check rejected them before scoring because it counted matching strings across the entire prompt. The corrected check validates both query positions and every numbered passage directly, preserving the original text. First, missing-plot and longest-list probes passed. No queries were dropped.

## Reproduction

Use the [private study setup](semantic-tuning.md#cuda-preflight-and-reproduction) with the 2025 [suggestion archive](suggestions.md), the frozen and tuned fusion checkpoints, and a new private output directory. The build and report steps use the semantic virtual environment. Run extraction and scoring with the CUDA research interpreter. For an existing run omit build, extract and score.

```sh
umask 077
.venv/bin/python -m training.binary_dev build
.venv/bin/python -m evals.retrieval.swarm_audit_binary check
(
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
  py=.cache/student-env/bin/python
  "$py" -m training.binary_dev extract
  "$py" -m training.binary_dev score
  "$py" -m evals.retrieval.swarm_audit_binary final
)
.venv/bin/python -m training.binary_dev report
```
