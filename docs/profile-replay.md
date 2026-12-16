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
