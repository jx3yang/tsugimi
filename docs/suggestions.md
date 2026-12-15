# Additional aggregate recommendation pairs

M2 · C5, C9–C13. [Neelagiri Aditya’s October 2025 anime dataset v1](https://www.kaggle.com/datasets/neelagiriaditya/anime-dataset-jan-1917-to-oct-2025/versions/1) lists 105,249 suggestions and a [CC BY-NC-SA 4.0 label](https://www.kaggle.com/api/v1/datasets/view/neelagiriaditya/anime-dataset-jan-1917-to-oct-2025). Keep this noncommercial research input isolated from public serving and commercial training. Preserve attribution and review upstream rights before redistribution. The [file endpoint](https://www.kaggle.com/api/v1/datasets/download/neelagiriaditya/anime-dataset-jan-1917-to-oct-2025/datasets%2Frecommendations.csv?datasetVersionNumber=1) supplies just two MAL IDs per row. No review text, users, profiles or per-user scores enter the adapter.

Run after preparing the [research index](mal-bulk.md), [aggregate 2022 table](feedback-sources.md) and [benchmark](benchmark-generation.md). Omit --fetch to force offline execution. A verified cached file requires no request.

```sh
.venv/bin/python -m evals.retrieval.suggestions .tsugimi/research.sqlite .cache/ratings/anime_anime.csv .cache/ratings/recommendations-2025.csv --fetch --queries .tsugimi/benchmark.jsonl
```

The 1,114,091-byte CSV has SHA-256 `771991d60f3c4c72fb097d1da0d1a067c2a9bacc9c113b779d30a52c053357a1`. The adapter validates positive IDs, excludes same-family and unknown works, rejects ambiguous mappings and retains each directed pair once. The observed file contained 105,249 distinct directed pairs, no self-links and 58,448 pairs matching both catalog endpoints before family filtering.

| Cross-family measure on 2026-12-14 | 2022 | 2025 | Additional | Union |
|---|---:|---:|---:|---:|
| Directed pairs | 45,744 | 57,796 | 13,378 | 59,122 |
| Seed titles | 3,985 | 5,791 | 1,841 | 5,826 |
| Single-reference queries with five or more suggested families | 483 | 601 | 122 | 605 |

Only 6,716 unordered pairs are new. Treat reverse edges and franchise variants as linked during splitting. These snapshots overlap heavily and share a community. The 2025 table conveys binary presence only. Never infer votes or rank from row order. The 2022 threshold of at least three votes covers 119 of 2,500 queries and cannot be applied to 2025. Use the common presence rule for matched comparisons. Missing edges remain unknown. Freeze models before measuring incremental support and report proxy recovery separately from independently judged relevance.
