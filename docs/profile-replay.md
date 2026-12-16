# Three-like profile replay

M2 · C5, C10–C13 · Registered before running, 2026-12-16. Hypothesis: restricting cosine voting to 50 neighbors improves mean Recall@100 over voting with every positive neighbor. Use the existing paired 95% viewer bootstrap. A lower bound at or below zero leaves improvement unestablished. Popularity is the nonpersonalized control. No fitting or tuning.

1. Read the pinned ratings and catalog through `ratings_graph.load_graph` with minimum support one. Keep ongoing or finished anime and collapse liked entries to binary inferred families. Use NumPy PCG64 seed 42. Take the first 256 viewers with at least four eligible families in a random permutation of all source rows. Hold each viewer out completely before applying training support thresholds.
2. Sample exactly three distinct families uniformly per held-out viewer without replacement. All remaining liked families are targets, even those absent from training. Train exclusively on the other viewers. Require at least ten distinct training viewers per family. Unsupported seeds contribute zero overlap. Keep three in the query norm.
3. Score training viewers by shared reference count divided by the square root of three times their supported family count. Keep positive similarities, with original row order breaking ties. Sum similarity-weighted binary votes from the top 50 or all positive viewers. Popularity uses training viewer counts alone. Exclude every reference family. Rank positive scores by descending value then ascending family ID. Never pad short lists. Process one profile at a time.
4. Report macro Recall@100, Recall@10, binary nDCG@10, underfilled and empty lists, support and paired differences. Scores of empty lists are zero. Report aggregates only. Use a private checkout with scipy installed.

```sh
PYTHONPATH=.cache/cf-libs .venv/bin/python -m evals.retrieval.profile_replay
```

This measures static co-preference reconstruction on archived accounts. It cannot establish future behavior, identity separation across source sites, or quality on anonymous single-title requests. Keep separate from [item retrieval](retrieval-methods.md) and [community proxy tests](golden-dataset.md).

## Results · 2026-12-16

After holdout, 1,525,169 training profiles had supported likes across 3,553 families. All 768 reference positions and 3,422 held-out target positions had training support. The earlier item experiment used different targets, a different population and a different unit of analysis. Compare methods only within this table.

| Method | Recall@100 | Recall@10 | nDCG@10 | Empty | Fewer than 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training popularity | 75.42% | 33.27% | .4115 | 0 | 0 |
| All positive cosine voters | 78.64% | 34.44% | .4309 | 0 | 0 |
| Nearest 50 | 23.83% | 18.54% | .2395 | 39 | 256 |
| Nearest 50 with an unseen like, post-hoc | 52.39% | 33.10% | .4022 | 0 | 250 |

The primary hypothesis failed. Nearest 50 lost 54.80 percentage points of Recall@100 against all positive voters (95% interval −58.61 to −51.13). All positive voters gained 3.22 points over popularity (+2.13 to +4.40). With binary interactions and unrestricted neighbors, cosine voting is a linear sum over the three reference columns weighted by inverse square root of viewer degree. It can also be computed as a weighted item projection.

The supervisor independently scored all 256 cases using the same split. In the 39 empty cases all 1,950 neighbors had no likes outside the references. The original method returned only 12.86 families per viewer on average. A follow-up skipped those voters before selecting 50. That recovered 28.55 points (+25.06 to +32.22) but averaged only 40.65 families. The original aggregate results reproduced exactly on the follow-up run. Source-order tie breaking can favor particular input blocks. Test shuffled ties and broader neighborhoods before concluding anything about a different K.

**Decision.** Use all positive voters as a profile research baseline. Keep this separate from the anonymous default. Test on another viewer sample with more recent titles and sparse profiles before making personalization claims.
