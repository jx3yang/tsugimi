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

## Results

2026-12-16 · Protocol commit `9f9fd33`, runner `14797cf`. **Keep the original 100 as the default.** The primary nDCG interval crosses zero. The recall gains warrant testing audience evidence in fusion. All metrics below use the frozen Jina-MLP and the same 119 single-title development requests. Support means at least three historical community votes for the family.

| Candidate source | nDCG@10 | Recall@10 | Pool recall | Distinct families across top tens | Median Jina seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid 100 | 0.43003 | 32.54% | 69.04% | 543 | cached |
| Hybrid 120 | 0.43155 | 32.33% | 72.82% | 542 | 2.62 |
| Hybrid 100 + 20 shrunk cosine | 0.43721 | 33.65% | 81.45% | 533 | 2.71 |
| Hybrid 100 + 20 popularity-penalized walk | 0.43791 | 33.98% | 81.44% | 531 | 2.71 |

Paired changes with 95% intervals and request counts in win/loss/tie order. Recall changes are percentage points. Only the first row's nDCG comparison was primary.

| Comparison | Δ nDCG@10 | W/L/T | Δ Recall@10 | W/L/T |
| --- | ---: | ---: | ---: | ---: |
| Shrunk vs Hybrid 120 | +0.00565 [−0.00573, +0.01610] | 46/38/35 | +1.32 [+0.10, +2.58] | 23/8/88 |
| Walk vs Hybrid 120 | +0.00635 [−0.00494, +0.01677] | 50/38/31 | +1.65 [+0.62, +2.72] | 24/6/89 |
| Shrunk vs Hybrid 100 | +0.00718 [−0.00289, +0.01823] | 44/39/36 | +1.11 [+0.29, +1.97] | 21/5/93 |
| Walk vs Hybrid 100 | +0.00788 [−0.00180, +0.01814] | 45/40/34 | +1.43 [+0.57, +2.36] | 22/4/93 |

### Where the gains went

Across 2,380 additions per arm, Hybrid added 57 supported candidates, shrunk cosine 174 and the walk 175. Respectively 79, 73 and 79 additions reached the top ten, including 12, 22 and 24 supported additions. Hybrid's additions included 57 upcoming titles and 30 missing synopses. Both audience methods added only released or ongoing works with complete synopsis coverage. Eligibility and evidence coverage differ across systems.

Remove the walk additions **after** scoring and the original 100 reach 0.43258 nDCG and 33.41% Recall@10. Reordering those 100 accounts for 0.87 points of the 1.43-point recall gain. The new entrants account for 0.57 points, subject to rounding. Both Jina's context and metadata IDF change with list membership. This diagnostic cannot separate their effects.

For *She and Her Cat: Everything Flows*, shrunk cosine lost 0.375 nDCG against Hybrid 120. *A Silent Voice* moved from input position 110 to first with two votes, pushing *Dareka no Manazashi* (five votes) to second. Sparse votes can penalize a plausible recommendation. Reader preferences remain unverified.

### Verification and next test

All 357 prompts fit in one context with one query and 120 passage markers (17,322–27,665 tokens). The longest prompt per arm passed release parity. Peak allocated GPU memory in the scoring loop was 1,957,740,032 bytes on an RTX 5060 Laptop GPU. Independent replay checked all ordered pools, token counts, hashes, baseline and expanded fusion logits (maximum absolute difference below 0.000001), metrics and intervals. A live shrunk-cosine CLI comparison for Attack on Titan reproduced all three top tens. Private prediction SHA-256 is `b36c1ce6762b549cf865cb07476f5860a864b9dce39feeba9d429a340947df97`.

Next check training and evaluation overlap. On identical ordered pools and training labels, compare a retrained control with an MLP that also sees collaborative similarity, shared support and a missing-data flag. Keep Jina frozen and retain the current checkpoint as a reference.
