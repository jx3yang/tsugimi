# Community supervision with reserved families excluded before scoring

M2 · C5, C10–C13 · 2026-12-16

The [semantic experiment](semantic-tuning.md) requires complete training contexts without development or reserved reference families. A contextual model can use any earlier passage and the trailing query sees the whole list. Masking a loss cannot prevent this. The [collaborative feature study](cf-fusion.md) uses the same rebuilt full training rows. Both are development studies. The sealed labels stay closed.

## Sources and construction

[The builder](../training/supervision.py) pins the catalog, MiniLM vectors, labeled 2022 suggestion snapshot, reference partitions and development inputs by digest. The [feedback adapter](../evals/retrieval/feedback.py) keeps directed recommendation edges, removes related works and self-family links, and takes the largest observed count per work pair. The builder then takes the maximum within each target family. A count of at least three contributes log2(1 + count). Lower counts and unobserved slots have zero gain. This is positive-only evidence, and no explicit dislike is imputed.

From 6,400 single-reference training families, 313 lack a reference plot, 5,394 lack an eligible suggestion, 60 have no supported family in the pool and one has no supported passage with a plot. **632 requests remain**, down from 695 under the [previous protocol](ranking-heads.md#fit-contract). All 100 positions per request are populated. Hybrid retains its normal upcoming-title policy. Exclusions apply during retrieval so the original lists cannot supply the missing positions or valid cached model outputs.

- Exclude all 1,719 development, validation and test reference families from every training input. Use only reference identities for this step. Disallow the reference's own franchise and repeated candidate families.
- Assign each eligible reference to a fold by interpreting SHA-256 of the UTF-8 string `42:<canonical family ID>` as a big-endian integer modulo five. Each fold uses the base rows of its held references for evaluation. Rebuild all other training pools after excluding those additional reference families. A held reference cannot occur on either side of an observed training pair in that fold.
- Preserve IDs, input order, empty passages, gains and fold assignments. A semantic loss excludes empty plots and renormalizes supported gains. Keep the fold-specific training exclusions when generating out-of-fold predictions for downstream learners. An optimization that reused embeddings across changed contexts would invalidate this control.

## Audit

The full training partition covers 4,502 distinct candidate families in 63,200 slots, including 1,621 empty plots. All 1,886 supported slots have a plot. 378 requests have at least two supported plots. There are 767 unordered pairs with support in both directions within training. Those directions are dependent observations. Of 11,900 development candidate slots, 8,662 share a family with a training candidate. These splits test unseen references with a shared candidate catalog. Performance for unseen candidate families needs a separate study.

Each fold excludes held references first. The next two columns account for the remaining attrition. An independent reviewer checked the rebuilt partitions.

| Fold | Held | No eligible edge | No pool hit | Fit requests | Supported slots | Empty supported plots | Distinct candidate families | Empty plots | Reciprocal pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 121 | 25 | 11 | 475 | 1,312 | 0 | 4,182 | 1,278 | 520 |
| 1 | 133 | 32 | 7 | 460 | 1,217 | 1 | 4,266 | 1,285 | 482 |
| 2 | 118 | 29 | 5 | 480 | 1,295 | 0 | 4,269 | 1,347 | 524 |
| 3 | 141 | 34 | 10 | 447 | 1,199 | 1 | 4,021 | 1,133 | 473 |
| 4 | 119 | 45 | 6 | 462 | 1,226 | 0 | 4,042 | 1,239 | 490 |

## Can we expand the training set?

The [inventory](../training/supervision_inventory.py) replays the same 6,400 training seeds and family exclusions with two binary sources. It checks the older [vote snapshot](../evals/retrieval/feedback.py) at any observed support and the October 2025 [Neelagiri suggestions](https://www.kaggle.com/datasets/neelagiriaditya/anime-dataset-jan-1917-to-oct-2025) through the [binary suggestion adapter](../evals/retrieval/suggestions.py). The latter provides directed edges without vote counts. Both snapshots draw on MAL, so overlapping records cannot count as independent votes.

| Evidence on Hybrid 100 | Requests with any supported plot | Supported plots across requests | Requests with at least two supported plots |
| --- | ---: | ---: | ---: |
| 2022 at least three votes, primary | 632 | 1,886 | 378 |
| 2022 any suggestion | 1,519 | 7,804 | 1,089 |
| 2025 any suggestion | 2,054 | 10,211 | 1,411 |
| Either snapshot, binary union | 2,071 | 10,362 | 1,422 |

The newer file adds 552 requests and 2,558 positive positions beyond binary 2022 coverage. The union provides 3.28 times as many training families as the primary study at the cost of weaker evidence. The 10,362 positions represent only 2,071 distinct requests. The current single-title training partition has a hard ceiling of 6,400 families before missing evidence. Reaching 10,000 distinct supervised requests requires additional sources or a larger partition with protected references preserved.

Keep binary supervision separate. First compare the graded objective and uniform mass over the same supported positions on the same 632 lists. Then vary binary coverage at fixed seeds before expanding the training population. Rebuild fold exclusions for the expanded population. Audit provenance and permitted uses before fitting or redistributing derived artifacts. The inventory did not modify training labels.

## Reproduction

Use the provisioned private checkout and the locked semantic environment. Set `umask 077`. The first command expects an empty or absent `.tsugimi/supervision-v1` directory. It refuses to overwrite a previous build. For an existing complete bundle run the other commands directly.

```sh
.venv/bin/python -m training.supervision
.venv/bin/python -m training.supervision_report
.venv/bin/python -m training.supervision_inventory
.venv/bin/python -m pytest -q tests/test_supervision.py
```

The private bundle contains `train.jsonl`, `fit-0.jsonl` through `fit-4.jsonl` and `report.json`. Import `training.supervision.load()` for the full set and `load(k)` for the fit rows with fold k excluded. Read the held fold as `[r for r in load() if r["fold"] == k]`. Each row carries `qid`, `seed`, 100 ordered `ids`, 100 aligned unnormalized `gains` and the seed's `fold`. Keep all rows, descriptions and raw source data out of Git.
