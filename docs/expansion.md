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
