# Frozen candidate recall and oracle ranking

This earlier retrieval diagnostic explains why [Jina-MLP](ranking-heads.md#experimental-default) can change Recall@10 while preserving Recall@100 on frozen pools.

C5 · Recompute the observed vote metrics without fitting, retrieving or modifying candidate lists. This [diagnostic](../evals/retrieval/ceiling.py) uses the frozen rankings and model manifest, [community suggestions](feedback-sources.md) and [local audience support](colikes.md).

```sh
.venv/bin/python -m evals.retrieval.ceiling .tsugimi/research.sqlite .tsugimi/fit-v1 .tsugimi/community.jsonl .tsugimi/colikes.npz
```

The unit is a single seed request. Count each distinct observed family with at least three recommendations once in the recall denominator. Each family's gain is the largest log2(1 + votes) among its observed titles. The oracle sorts the retrieved top 100 by these gains and discounts the first ten. Its denominator is the ideal DCG over **all** observed families. This upper bound ignores placement constraints such as preview slots. The replay checks catalog and audience fingerprints, matching requests and candidate sets, family uniqueness, reference exclusion and reproduction of the recorded nDCGs.

## Observed results

| Seed cohort | Requests | Method | Recall@10 | Recall@50 | Recall@100 | nDCG@10 | Oracle@10 |
|---|---:|---|---:|---:|---:|---:|---:|
| All | 119 | Hybrid | .2498 | .5476 | .6904 | .3137 | .8494 |
| All | 119 | Content | .2181 | .5636 | .6904 | .2561 | .8494 |
| All | 119 | Collaborative | .2638 | .5818 | .6904 | .3180 | .8494 |
| Supported | 95 | Hybrid | .2442 | .5305 | .6692 | .3150 | .8487 |
| Supported | 95 | Content | .2106 | .5603 | .6692 | .2597 | .8487 |
| Supported | 95 | Collaborative | .2710 | .5831 | .6692 | .3388 | .8487 |
| Unsupported | 24 | Hybrid | .2723 | .6153 | .7743 | .3088 | .8523 |
| Unsupported | 24 | Content | .2475 | .5767 | .7743 | .2416 | .8523 |
| Unsupported | 24 | Collaborative | .2350 | .5767 | .7743 | .2353 | .8523 |

All values are macro averages. Supported means the seed has at least one pair with ten or more co-likes anywhere in the catalog, independent of the returned list and observed votes. The collaborative model's aggregate change masks a lower result on the 24 unsupported requests. Both content retrieval and reordering have room to improve. This split is exploratory. No thresholds or models were adjusted. Missing suggestions remain unjudged and these metrics measure historical vote recovery only.

The 2026-12-14 replay used rankings SHA-256 `a9787a4223021131fb988e3ec74cf4cdbb2a33d60e8313239c1ef545fdb44e8d` and community SHA-256 `69d9a35a26180a14831bf321fdd32c0a6fa7624b96bd8c56d72648e7bfe81497`.
