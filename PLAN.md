# Tsugimi engineering plan

The [generative training roadmap](docs/onerec/training.md) defines the next swarm, its independent checks and the path from catalog grounding and collaborative pretraining to direct ranking and ordered list generation.

The [OneRec research plan](docs/onerec/README.md) starts with anonymous reference-to-item generation and a constrained semantic ID index. Evaluate complementarity with Hybrid before testing a replacement. Session learning remains a separate future track.

The [expanded anime benchmarks and retraining plan](docs/anime-benchmarks.md) cover narrative series and films. Prioritize explicit constraints, independent discovery judgments and fresh training splits before testing specialist routing. Keep [deferred media](docs/backlog.md) separate from headline benchmarks.

[![Tsugimi catalog, live recommendations and offline learning](docs/recommendations.png)](docs/recommendations.svg)

**Implementation started · 2026-12-14 · [M1 and M2 status](docs/status.md).** Start with the [end-to-end design review](docs/architecture.md). The [original pipeline](docs/baseline.md) provides comparison cases. Its implementation and stage order impose no compatibility requirements. Owner direction is a complete anime and manga search product, reusable Python components, local use, self-hosting and a public website. Start from an empty catalog. No legacy import or export compatibility work is planned.

A reader should be able to describe a story or enter a title, narrow results by medium, open a work and follow its source. The installed CLI works offline after setup. A single web application serves local browsers, private installations and the public deployment. The target is one versioned catalog and ranking engine across clients. Today the private research runner and public demo are separate. See [source and product contracts](docs/product.md).

**Source strategy** — Reuse AniList GraphQL as the anime and manga metadata baseline. The LLM API and embedding model are open decisions. Groq and MPNet are historical references only. Add complementary sources where they improve coverage. Check allowed operations per provider during integration. AniList bulk collection requires separate authorization. A permitted supplemental feed can seed the offline index independently.

See the [AI development workflow history](workflow/README.md) for reusable process decisions and lessons across milestones.

## Search and recommendations

Treat discovery and conversational refinement as first-class outcomes. The [recommendation design](docs/recsys.md) adds C9–C13 covering query rewriting, LLM item and ranking signals, candidate generation, targeted fine-tuning and optional personalization. Evaluate modern techniques from M2 onward. Keep the lexical path as a control. The [current research default](docs/ranking-heads.md#experimental-default) is hybrid retrieval followed by Jina v3.5 synopsis scores and trained MLP fusion. Keep hybrid as a standalone control. The [latest development replay](README.md#benchmark) covers single titles. Evaluate multiple references and free text independently before any serving decision.

## Golden dataset

Before new teacher labeling or model runs, check the [native model audit](docs/ranker-architecture.md) and [matched evidence protocol](docs/matched-ranking-plan.md).

No human labelers are available. Use the [operational evaluation contract](docs/golden-dataset.md#operational-evaluation-without-human-labels) for separate mechanical checks, community proxy measurements and controlled blind model reviews. Keep the proposed 40-request human pilot and subsequent 120 development and 120 sealed requests deferred. Production relevance remains unverified.

## First slice implemented on synthetic data

The offline demo covers ingestion, catalog resolution, release, search and browser details. Continue testing missing descriptions, conflicting identifiers, failed refreshes and medium filters. See the [current handoff](docs/status.md) for remaining M2 work.

## Proposed decisions

| Decision | Reason and cost | Reconsider when |
|---|---|---|
| D1 · One Python 3.12 package, uv lock, argparse, sqlite3, HTTPX, Pydantic, optional NumPy and encoder dependencies | Removes the Rust/Python handoff and isolates model dependencies. Typed boundary validation and static checks compensate partly for losing Rust compile-time guarantees. ML wheels remain heavy. Separate GPU environment only on demand. | Profile first. Restore a native kernel only for a measured bottleneck. |
| D2 · One writer, synchronous stages, SQLite and immutable release directories | Transactions replace bespoke queues. No broker or database service to operate. Serial calls limit throughput. | If refresh misses its window, add bounded workers behind one writer with completion accounting. Multiple writers justify reviewing SQLite. |
| D3 · Exact aliases and SQLite FTS5 baseline, hybrid challenger | Lexical search supports rare terms and missing plots. Dense retrieval may improve paraphrases but adds model and matrix costs. | Select the simplest candidate meeting relevance and resource gates. Benchmark approximate retrieval only if exact dense scans miss latency goals. |
| D4 · Source text control plus LLM signals at retrieval and ranking | Avoids requiring paid generation to test retrieval. Raw descriptions may be noisy. Summaries can omit clues or invent facts. | Select each stage independently through the [evaluation gate](docs/verification.md). |
| D5 · Explicit non-adult selection for both media | Replaces a fragile genre heuristic. Missing classification reduces coverage, especially for unclassified sources. | Owner confirms inclusion policy and how to handle unknowns before live ingestion. |

All choices are proposals. On approval record date, rationale and superseding decision IDs in docs/decisions/. Keep this table as the index.

## Repository and ownership

| Path | Responsibility |
|---|---|
| `src/tsugimi/cli.py`, `web.py`, `templates/` | Installed entry points and display |
| `src/tsugimi/contracts.py`, `catalog.py`, `ingest.py` | Identity, records, snapshots and ingestion |
| `src/tsugimi/anilist.py`, `manami.py`, `coverage.py`, `enrichment.py` | Source-specific adapters and research projection |
| `src/tsugimi/search.py`, `lexical.py`, `channels.py`, `vectors.py` | Lexical and dense retrieval |
| `src/tsugimi/intent.py`, `franchise.py`, `recommend.py` | Intent, exclusions and hybrid candidates |
| `training/`, `scripts/experiment` | Research CLI, evidence preparation, model adapters, fitting and replay |
| `evals/retrieval/`, `tests/` | Offline comparisons, fixtures and checks |
| `scripts/`, `.github/workflows/` | Bootstrap, acquisition, verification and CI |
| `AGENTS.md`, `docs/`, `workflow/` | Session entry, contracts, evidence and reusable process decisions |

CLI and web compose operations. Operations depend on pure contracts and narrow store/provider interfaces. Adapters implement those interfaces. Keep SQL within the owning catalog or retrieval adapter and remote payloads inside provider clients. Search reads only a published snapshot. No import-time I/O. Add packages only when concrete boundaries require them.

## Delivery sequence

| Phase | Work and dependency | Exit evidence |
|---|---|---|
| M0 · Review | Confirm product examples, data policy and pilot targets. | Record approval before implementation. |
| M1 · First end-to-end slice | Establish Git, package, lock, CI and contracts. Test two synthetic pages for both media. Use AniList-shaped fixtures through a lexical index, CLI and minimal browser search. Test supplemental merging. Exercise deterministic fixtures and review tooling. | Both clients find the right adaptation. Replay after interruption preserves IDs. CI catches cursor mutation. Document permitted uses and pilot coverage or flag data blocker. |
| M2 · Retrieval selection | Benchmark lexical, dense and hybrid search, then rewrites, LLM facets and reranking. Measure seed-based discovery. Freeze proxy development inputs and reserve unseen groups. Verify candidate parity and judge controls. Validate live source capabilities and coverage. | Empty root to offline CLI results for anime and manga. Publish real data only after source gate. |
| M3 · Web and API | After M1 freeze API examples and develop UI against doubles alongside M2. Integrate M2 engine, follow-ups, editable preferences and evidence. | Browser, HTTP and CLI agree on IDs and order. Local and private deployment smoke passes. |
| M4 · Catalog and quality | Complete approved backfill and scheduled refresh. Run targeted fine-tuning and distillation experiments on diagnosed gaps. Test session preferences. | Both media meet agreed coverage and relevance. Relevant B1–B8 differences documented. Refresh and withdrawal rehearsed. |
| M5 · Public release | After M3/M4 and independent labeling, score the locked finalist on sealed cases and rehearse deployment, load, rollback and recovery. | [Operations](docs/operations.md) and [verification](docs/verification.md) gates pass for all three profiles. |

See [component contracts](docs/components/design.md) and [agent procedures](AGENTS.md).

## Remaining decisions

Confirm provider budget, minimum plot coverage per medium, content policy, initial languages, host capacity and refresh interval. The pilot uses English, manual refreshes and local data. The separate Jina research runner needs CUDA for live scoring. Confirm deployment rights and hardware before serving it.
