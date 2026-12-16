# Audience expansion of hybrid retrieval

M2 · C5, C10–C13 · 2026-12-16 · Offline development experiment only.

## Protocol fixed before scoring

Hypothesis: reserving the tail of a 100-item hybrid shortlist for audience neighbors can recover additional supported families. Use only the 119 [single-title development requests](ranking-heads.md#experimental-default). No fitting, regrading, held-out queries or Jina scoring. Reject a mismatch in any source digest, seed ID or ordered baseline ID. Use the raw query as the only request input. Restrict to unconstrained single-title similarity.

1. Retrieve hybrid's 100 and verify exact replay. Exclude the seed family and every baseline family from the expansion channel. Scan the full pinned local anime catalog for released or ongoing works with a positive [Cooper Union co-like score](colikes.md). Order by descending shrunk cosine, then smaller local work ID. Keep only the strongest work per inferred family.
2. Merge before final truncation. Keep hybrid ranks 1–80. Reserve up to 20 slots for new families. With N new families, retain the original first 100−N results in order and append those N. Cold starts reproduce the original ranking. This rule may displace tail previews. It never promotes a preview.
3. Freeze all ordered pairs of pools before reading [community suggestion labels](feedback-sources.md). Report coverage, changed slots and mean per-request Recall@100 as the primary metric. A family counts if any title receives at least three eligible recommendations. Measure gains and losses against all supported families, including those outside both pools. Require nDCG@10 and Recall@10 to remain unchanged.
4. Compute paired differences as expansion minus baseline on all 119 cases, including cold starts. Use the existing 10,000-resample request bootstrap with seed 42 and 95% percentile intervals. Treat an interval spanning zero as inconclusive. Report results even on failure. This comparison estimates change in retrieval coverage only.

The two archives contain different signals but reflect overlapping audiences, historical popularity and exposure. Results are weak evidence for the supplied cohort. Better Recall@100 would not establish higher final ranking quality. A new pool would require fresh reranking, since Jina scores depend on the whole candidate context.

## Replay and result

Run from the prepared private research checkout with semantic dependencies installed. The command expects the pinned catalog, MiniLM, vectors, co-like cache, deep-scale-v1 inputs and recommendation archive. It checks exact fixture hashes and rejects rebuilt archives with different bytes. The test fixture checks that one displaced item can change Recall@100 in either direction.

```sh
.venv/bin/python -m pytest -q tests/test_expansion.py tests/test_colikes.py
.venv/bin/python -m evals.retrieval.expansion
```

| Development metric | Hybrid | With expansion | Mean paired change and 95% interval |
| --- | ---: | ---: | --- |
| Recall@100 | 69.04% | 74.93% | +5.89 percentage points [+3.56, +8.35] |
| Recall@10 | 24.98% | 24.98% | 0 [0, 0] |
| nDCG@10 | 0.3137 | 0.3137 | 0 [0, 0] |

All baseline lists matched. Expansion changed 95 of 119 lists, each by 20 slots. Recall@100 improved on 48, declined on 14 and tied on 57. Independent reconstruction from the audience matrix matched the paired pool SHA-256 `463de0394979b6ab0467133a1d50e62e1158a5896482c0d8a3fa0eb3e726b3d9` and the recall difference.

A follow-up coverage check found fewer distinct families across the 119 lists (2,762 to 2,570), fewer upcoming slots (262 to 210) and fewer missing synopses (128 to 97). The coverage tradeoff and losses on individual requests warrant separate investigation before adoption. The default is unchanged.

## Follow-up with frozen Jina-MLP

After seeing the retrieval result, we fixed one exploratory comparison on the same 119 development cases. The primary endpoint is paired nDCG@10, with Recall@10, Recall@100 and distinct top-ten families as diagnostics. Keep the existing checkpoint ensemble, features and supported-family labels. Only the shortlist rule changes. The audience matrix adds evidence at retrieval, so this tests complete systems.

The runner verifies asset digests and the ordered pool hash, matches every original synopsis by content hash, reconstructs the baseline logits and compares one fresh baseline list against the native release model and cached scores. It rescores all documents together on each of the 95 changed lists, recomputes list-dependent features, and checks exact prediction equality for 24 unchanged lists. It writes local predictions before opening the pinned evaluation votes. Use a new private output filename for each replay.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
.cache/student-env/bin/python -m training.expanded_replay .tsugimi/expanded-jina-v2.json
```

| Frozen fusion metric | Standard pool | Expanded pool | Paired change and 95% interval | Wins / losses / ties |
| --- | ---: | ---: | --- | ---: |
| nDCG@10 | 0.4300 | 0.4332 | +0.0032 [−0.0091, +0.0155] | 43 / 36 / 40 |
| Recall@10 | 32.54% | 33.33% | +0.79 percentage points [−0.29, +1.89] | 21 / 12 / 86 |
| Recall@100 | 69.04% | 74.93% | +5.89 percentage points [+3.56, +8.35] | 48 / 14 / 57 |

The supervisor independently matched the pool hash, all synopsis hashes, the 95 live prompt lengths and the metrics from the raw suggestion archive. Recomputing fusion with NumPy from the weights and features differed by at most 0.000001 in absolute logit value. This check used the saved Jina outputs. It did not repeat all GPU inference.

The extra 1,900 slots contained only 338 distinct titles. Just 67 added slots reached the top ten, 17 with community support at the evaluation threshold. Across lists, distinct top-ten families grew from 543 to 556 even as distinct top-100 families fell. For The Disappearance of Haruhi Suzumiya, Steins;Gate entered at first place with 16 votes. For Wolf’s Rain, hybrid placed Casshern Sins and Ergo Proxy at 97 and 98. Standard fusion brought them to fifth and first. Expansion discarded both before fusion and nDCG@10 fell by 0.3616. Even retained items can change scores because the full list provides context.

**Decision.** Keep standard retrieval. Both top-ten intervals span zero. Further work should measure how often added supported families beat displaced supported families and separate direct substitutions from changes to the scores of retained candidates. Freeze a fresh split before making a confirmation claim.
