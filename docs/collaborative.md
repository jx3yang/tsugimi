# Offline collaborative neighbors

C10–C13 · The [prototype](../evals/retrieval/collaborative.py) reads a local ratings snapshot and computes signed similarities to one anime. It makes no network or model calls. See the [real snapshot pilot](feedback-sources.md#local-pilot) for a separate test. Use permitted, pseudonymous data for offline experiments and keep inputs and outputs private. See [behavioral data prerequisites](recsys.md) before considering product use.

```sh
.venv/bin/python -m evals.retrieval.collaborative /private/ratings.csv --seed 42 --limit 20
```

Provide UTF-8 CSV headed `user_id,anime_id,rating`. Sort pseudonyms as text in ascending Unicode order (for example 1, 10, 2). Use positive integer anime IDs in one namespace, matching the seed. Map IDs to the eligible release before combining with catalog results. Use a chronological training cutoff and one explicit integer score from 1 through 10 per user and title. A blank rating counts as missing. The value -1 counts as implicit interaction. Neither contributes to the score. Convert any other source conventions upstream.

The streaming pass keeps up to 201 explicit scores for one user and discards the entire group when it exceeds `--max-degree 200`. It rejects repeated explicit ratings within the retained group. It updates only seed-to-item overlaps. Memory scales with the degree cap and distinct candidates. Output contains item IDs, aggregate counts and scores. Counts of explicit, implicit and missing rows include skipped groups.

For each co-rated pair, center both scores at 5.5, compute cosine on their shared users and multiply by `support / (support + shrinkage)`. The default shrinkage is 10. Positive values indicate agreement, including shared dislikes. Negative values indicate disagreement. The midpoint ignores individual rating scales. Use `--center user` to subtract each user's mean over all explicit ratings in the supplied training window. This mode skips profiles with fewer than three scores and removes pairs where either deviation is zero before counting support. Neighbors below `--min-support 5` are omitted. The minimum supported setting is 2. Results sort by descending signed similarity and then ascending item ID. Use positive scores for recommendations and track negative scores separately. An empty list indicates insufficient evidence. A support threshold alone does not guarantee privacy or relevance.

Run `.venv/bin/python -m pytest -q tests/test_collaborative.py` for synthetic checks of ordering, clipping, shrinkage, signs, exclusion of implicit events, input validation and CLI privacy.
