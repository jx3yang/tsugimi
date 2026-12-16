# Learning from community suggestions

Historical baselines. The hybrid lists support subsequent studies. The earlier learned rankers are separate from the current MLP. See [current ranking design](ranking-heads.md#experimental-default).

M2 · C5, C9–C13 · 2026-12-14. The experiment tests whether historical suggestions improve the ordering of single-reference anime requests. The serving path remains unchanged. Keep the models, rankings and evidence private. These archives lack the human judgments needed to approve a default.

## Freeze before fitting

Of 10,000 synthetic requests, 2,500 have one reference. Block all 1,997 unique reference families at both ends of each training edge. This also removes reverse links and known sequels involving those families. The audience feature comes from a separate ratings archive and may cover the reference itself. This measures generalization to unseen suggestion groups with catalog and historical feature access. It cannot establish chronological generalization or eliminate overlapping voters.

On the [2022 graph](feedback-sources.md), keep the strongest observed candidate in each family, break ties by ID, and compare only different vote counts under a common seed. Sample at most 64 comparisons per seed, using its ID as the random seed. No missing suggestion enters training as a negative. The 622 eligible seeds supplied 18,222 comparisons. Fit a linear pairwise logistic model on preferred minus less preferred features, starting at zero with 400 full batch steps of size one and L2 coefficient 0.01.

Content features include metadata and MiniLM cosine, genre Jaccard, format match, exponential year proximity and the catalog prior. The collaborative variant adds [shrunk audience overlap](colikes.md). Missing overlap contributes zero. Reorder only released entries from the hybrid top 100 with stable tie handling. Preserve upcoming positions, candidate membership and franchise exclusion. Models require matching catalog, embedding cache and audience digests.

## Matched comparisons

For 119 distinct development seeds, require at least five other families with three or more suggestions each. Compute [observed-vote nDCG](feedback-sources.md#observed-vote-evaluation) and bootstrap 10,000 paired samples of seed families with seed 42. These are historical recommendation recovery metrics. Unobserved items earn no measured gain even if relevant.

| Method | Vote nDCG@10 | 95% interval for change from hybrid |
|---|---:|---:|
| Hybrid | 0.3137 | reference |
| Learned content | 0.2561 | −0.0918 to −0.0257 |
| Learned with audience | 0.3180 | −0.0300 to +0.0373 |

[Candidate diagnostics](ceiling.md) found 69.0% family recall at 100 and a drop on 24 seeds with no audience neighbors. This motivated a separate test of keeping the hybrid order whenever none of the returned candidates has supported overlap.

Use the [2025 suggestions](suggestions.md) as binary membership, with equal gain per observed family. Exclude all previous evaluation families and retain the first eligible query per remaining family in frozen benchmark order, requiring at least five suggested families. Of 441 additional requests, 262 had no supported candidate. The snapshots overlap and the newer file has no vote counts. Compare methods within each table only.

| Method | Binary nDCG@10 | 95% interval for change from hybrid |
|---|---:|---:|
| Hybrid | 0.2116 | reference |
| Learned with audience | 0.1963 | −0.0296 to −0.0008 |
| Hybrid fallback without support | 0.2092 | −0.0123 to +0.0074 |

Keep the fitted rankers experimental. Next test candidate expansion separately from reranking on new requests. Compare against popularity, check newer titles and collect independently judged intent-specific examples before promotion.

## Reproduce locally

Prepare [semantic vectors](semantic-evaluation.md), [benchmark](benchmark-generation.md), both suggestion tables and the audience cache first. Use new output directories for each run.

```sh
export OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
db=.tsugimi/research.sqlite
aud=.tsugimi/colikes.npz
q=.tsugimi/benchmark.jsonl
run=.tsugimi/fit-v2
review=.tsugimi/fit-review-v3
"$py" -m evals.retrieval.learn "$db" "$run" --audience "$aud"
"$py" -m evals.retrieval.learn "$db" "$run" --audience "$aud" --query 'i want some animes like attack on titan'
"$py" -m evals.retrieval.ceiling "$db" "$run" .tsugimi/community.jsonl "$aud"
"$py" -m evals.retrieval.transfer "$db" "$run" "$q" "$aud" .cache/ratings/recommendations-2025.csv
"$py" -m evals.retrieval.review_sample "$db" "$run" "$review" .cache/ratings/anime_anime.csv "$q"
"$py" -m evals.retrieval.annotate "$review/first/pool.jsonl" "$review/first/grades.tsv"
```

For the second reviewer use second in place of first. Share only that reviewer's blind interface. Each of the 119 requests includes the union of all top tens, five deeper candidates where available and up to three distinct suggested families missing from the entire top 100. The extra 241 candidates bring the total to 2,794 cards per reviewer. The two queues shuffle the same candidates independently. The teacher input contains only query IDs, text and work IDs. Reject incomplete reviews. Keep model suggestions and votes hidden from reviewers and separate from adjudicated grades. This synthetic development pool cannot replace an independent test of real requests.

After independent reviews, follow [adjudication](adjudication.md) to capture agreement, resolve disputed candidates and check final scores against the first queue.
