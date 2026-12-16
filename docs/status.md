# Tsugimi handoff · 2026-12-15

## Current implementation

M1 has an offline demo, CI and a shared CLI and browser search service. M2 work covers C1–C5 and C9–C13. Start with the [README](../README.md) for runnable examples and [PLAN.md](../PLAN.md) for release gates.

- **Catalog.** The pinned private [Manami and MAL index](mal-bulk.md) contains 18,313 works and 15,662 synopses. The [lookup fallback](ranking-heads.md#reference-lookup) can use an additional 563 works only as inputs. Keep snapshots, grades, checkpoints and predictions outside Git. Public catalog rights and content classification remain open.
- **Ranking.** Use `scripts/experiment "anime like Frieren"` for Jina-MLP. Hybrid supplies the shortlist. Use `--method hybrid` for retrieval alone or `--compare` for both. The [fit contract](ranking-heads.md#fit-contract) describes the 695 training lists. This choice applies to the research runner. The demo, installed CLI and web service retain their existing defaults.
- **Query coverage.** The [multi-title path](ranking-heads.md#multiple-references) excludes all seed families and scores the same candidates per reference. The [discovery path](ranking-heads.md#free-text-discovery) transfers the single-title MLP to soft attributes and request text. Both need independent evaluation. The 10,000 synthetic cases check mechanics separately from relevance.
- **Evidence.** The [benchmark](../README.md#benchmark) replays 119 single-title development lists with community gains. No sealed human test has been used to promote a model. Review the [architecture audit](ranker-architecture.md) before fitting. [Retired experiments](retired-experiments.md) explain evidence exclusions.

## Verification and next work

On the prepared checkout, the default and standalone hybrid paths both returned 100 candidates for Frieren. Cached replay matched the 119 ordered pools and saved predictions within tolerance. The last verification ran 20 experimental CLI tests in the model environment and `scripts/check` on Python 3.14 with semantic extras (492 passed, 3 skipped) and Python 3.12 minimal (464 passed, 17 skipped). The full GPU benchmark was not repeated for documentation cleanup.

Next collect independent [human judgments](golden-dataset.md) for single-title, multiple-title, mood and constraint requests. Evaluate reference selection separately. Validate order sensitivity, end-to-end latency, deployment rights and rollback before serving. See the [handoff before cleanup](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/status.md) for historical runs.
