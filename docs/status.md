# Tsugimi handoff · 2026-12-19

## Generative retrieval and ranking plan

M2 · C5, C9–C13 · Based on `ce0da2a`. [Training roadmap](onerec/training.md) recorded for a later swarm. No new implementation, training or serving changes. When resumed, start the SID and matched dense toy controls alongside profile and teacher data preparation. Require independent verification before scaling.

## Semantic ID foundation

M2 · C5, C9–C13 · Based on `e0f1886`. [Reproduction and findings](onerec/foundation.md). The five folds and outer catalog now have reproducible shared and unique indexes. Use only `.tsugimi/sid-v1-stable`. The first capped pilot had moving assignments. Python 3.14 semantic checks passed (682 passed, ten skipped), as did Python 3.12 minimal (643 passed, 35 skipped, one Starlette warning). No decoder fit or serving change. Next verify exact masked path probabilities and dense parity on toy catalogs before training.

## Semantic ID research plan

M2 · C5, C9–C13 · Based on `0ade41c`. The [OneRec study](onerec/README.md) is planning only. Reproduced the 37.38% recall ceiling for a generator limited to observed positive targets. Next freeze inner folds and test that every eligible work can be addressed after training-only codebook fitting. No model runs, training, index or demo changes. See the [comparison contract](onerec/experiments.md) for the independent gates.

## Soft preference pilot

M2 · C5, C9–C13 · Based on `7206531`. [Strong-model probes and local system prompt controls](soft-tags.md) compare policy instructions and parser context separately. Keep the existing studio. Replayed six profiles through tuned ranking. Local generation failed controls. Next isolate retrieval and fusion effects on independently assessed queries. Python 3.14 semantic checks passed (674 passed, ten skipped) and Python 3.12 minimal passed (641 passed, 29 skipped and a Starlette warning).

## Comfort query case study

M2 · C5, C9–C13 · On `39ba66e` the [comfort trace](comfort-case.md) reproduced all 300 retrieval and final positions across three arms. Removing inferred preferences changed almost the entire candidate list. Next separate explicit and inferred evidence, and check thin descriptions against opposite moods. Private diagnostics only. No model, serving or training changes.

## Incremental query understanding on tuned ranking

M2 · C5, C9–C13 · Based on `70be3f9`. The [paired tuned replay](incremental-understanding.md) supersedes the raw comparison below for product decisions. Five compliant results rose from 147/288 to 286/288 through format and runtime filtering. Historical title metrics were unchanged. The supervisor verified the controls and full comparison. Run `training.incremental_report` with private artifacts. Python 3.14 semantic checks passed (663 passed, ten skipped), as did Python 3.12 minimal (630 passed, 29 skipped, one Starlette warning). No serving or training changes. Next validate the format parser on fresh negative cases and evaluate mood fit independently before enabling rewrites.

## Paired query understanding benchmark

M2 · C5, C9–C10 · On top of `018aafe`, the [paired benchmark](understanding-benchmark.md) replays 1,000 titles and 1,200 discovery requests. Keep raw, structured, semantic hint and synopsis eligibility comparisons separate. Independent review reproduced all title positions and checked every discovery list. Both [LLM preflights](ranker-architecture.md#local-discovery-hint-control) stopped on failed controls. No studio, data deployment or training changes. Next test mood fit using independently judged fresh queries. The shared comfort results used fallback tags. Python 3.14 semantic checks passed (655 passed, ten skipped), as did Python 3.12 minimal (622 passed, 29 skipped, one Starlette warning).

## Experimental query interpretation

M2 · C5, C9–C10 · Based on `d0475b0`. Run `.venv/bin/python -m training.query_rewrite "what'll get my heart racing?"` on the private index. The [development replay](query-rewrite.md) routed 48/48 implicit requests to discovery and eliminated confirmed format violations on returned slots. One format request underfilled. The opt-in Hybrid experiment has no studio or weight change. Python 3.14 semantic checks passed with 642 tests and ten skips. Next compare mood fit on new blinded cases before adopting any rewrite or testing an LLM challenger.

## Implicit discovery

M2 · C5, C9–C13 · On top of `31dcbae`, the [genre-free replay](anime-benchmarks.md#when-the-viewer-only-describes-a-feeling) adds 24 training and 48 evaluation prompts without changing the frozen topic suite. Run `training.discovery_replay` with `--implicit`. Of 48 requests, 45 entered discovery. Next address figurative “like” and incidental tags such as “heart racing”, then evaluate soft hints against raw text. No live behavior, fit or judge change. Python 3.14 semantic checks passed with 616 tests and ten skips.

## Expanded anime evaluation

M2 · C5, C9–C13 · Built on `962b770`. The [benchmark report and commands](anime-benchmarks.md) cover 1,000 resolved title requests, 1,152 discovery requests and the 24-string tuned pilot. The supervisor reproduced all 169,900 title candidates and independently checked discovery constraints. Use the new 699 title training lists and 576 discovery prompts only after the documented support, split and judgment gates. No new training or serving change. Next fix format and duration handling before ranking, collect separate discovery training and evaluation judgments, then test shared versus routed fusion. The broad alias recovery probe regressed on discovery.

`scripts/check` passed on Python 3.14 with semantic extras (614 passed, 10 skipped) and minimal Python 3.12 (581 passed, 29 skipped, Starlette test client deprecation warning). Private experiments require the research snapshots. No relevance metric for subjective discovery yet.

## Current implementation

M1 has an offline demo, CI and a shared CLI and browser search service. M2 work covers C1–C5 and C9–C13. Start with the [README](../README.md) for runnable examples and [PLAN.md](../PLAN.md) for release gates.

- **Catalog.** The pinned private [Manami and MAL index](mal-bulk.md) contains 18,313 works and 15,662 synopses. The [lookup fallback](ranking-heads.md#reference-lookup) can use an additional 563 works only as inputs. Keep snapshots, grades, checkpoints and predictions outside Git. Public catalog rights and content classification remain open.
- **Ranking.** The [recorded studio](demo.md) uses `scripts/experiment --method tuned` with metadata, audience and tuned synopsis evidence. Use `scripts/experiment "anime like Frieren"` for the legacy Jina-MLP. Hybrid supplies the shortlist. Use `--method hybrid` for retrieval alone or `--compare` for both. The [fit contract](ranking-heads.md#fit-contract) describes the 695 training lists. This choice applies to the research runner. The demo, installed CLI and web service retain their existing defaults.
- **Query coverage.** The [multi-title path](ranking-heads.md#multiple-references) excludes all seed families and scores the same candidates per reference. The [discovery path](ranking-heads.md#free-text-discovery) transfers the single-title MLP to soft attributes and request text. Both need independent evaluation. The 10,000 synthetic cases check mechanics separately from relevance.
- **Evidence.** The [benchmark](../README.md#benchmark) replays 119 single-title development lists with community gains. No sealed human test has been used to promote a model. Review the [architecture audit](ranker-architecture.md) before fitting. [Retired experiments](retired-experiments.md) explain evidence exclusions.

## Verification and next work

The [semantic pilot](semantic-tuning.md#cuda-preflight-and-reproduction) passed CUDA preflight on [strict splits](supervision.md). All 751 base lists passed the [joint comparison](cf-fusion.md#three-way-results). All five folds and the [tuned fusion comparison](semantic-tuning.md#matched-fusion-results) are complete.

M2 · C5, C9–C13 · Integrated through `7d177b8` plus the [expanded replay](expansion.md). Run `scripts/experiment --studio` on the private checkout. The local browser shares the CLI engine and serialized GPU access. Verified live Hybrid in Chromium at desktop and phone widths, four HTTP/CLI ranking comparisons, rejection of invalid requests and busy recovery. Repeated live Jina-MLP queries returned the same top five for Frieren. No public deployment.

- The [intent replay](intent-evaluation.md) passed all 10,000 clean requests. On 2,323 synthetic typos there were 2,121 correct, 194 abstentions and eight wrong. Bare titles require exact aliases. Unknown-title suggestions can be slow and irrelevant.
- The cached benchmark reproduced the 119 baseline lists. [Audience expansion](expansion.md) improved Recall@100 but did not establish better top-ten results after fresh GPU scoring of all changed lists. Retain Hybrid retrieval and Jina-MLP fusion.
- `scripts/check` passed with Python 3.14 semantic extras (569 passed, six skipped) and Python 3.12 minimal (536 passed, 25 skipped). The research runtime passed 60 focused tests with one skip. The minimal environment skips optional dependency paths.

The [new ratings audit](feedback-sources.md#observed-full-file-audit) covers 148.17 million rows. Use `python -m evals.retrieval.ratings_source` to check upstream revisions. The latest verified snapshot lacks event times. [Anonymous retrieval](retrieval-methods.md#development-results) supports keeping the original 100 and testing 20 appended families from shrunk cosine or a popularity-penalized walk. The supervisor reproduced the new rankings and metrics. A [separate viewer test](profile-replay.md) found all positive voters beat top 50. These offline experiments have no serving effect.

Follow the [saved retrieval roadmap](retrieval-methods.md#next-experiments-and-proposed-architecture). The [120-candidate benchmark](union-replay.md#results) passed prompt and parity checks. Keep both audience pools opt-in. Audience features passed the metadata-only comparison on both pools. The [popularity controls](audience-control.md) and [incremental semantic comparison](cf-fusion.md#three-way-results) passed. Tuned Jina improved standalone ranking but missed the combined promotion gate. The [short-form study](backlog.md) is deferred. Review the [24-request discovery pilot](anime-benchmarks.md) failures and verify [judge controls](anime-evaluation.md) before assigning relevance scores. Investigate the eight incorrect assignments, build independent multi-title and mood controls under the [evaluation protocol](golden-dataset.md#operational-evaluation-without-human-labels) and measure ranking sensitivity to candidate order. We have no human labelers. Model judge reliability and reader satisfaction remain unverified. Validate latency, deployment rights and rollback before serving.
