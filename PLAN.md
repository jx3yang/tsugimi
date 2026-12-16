# Tsugimi engineering plan

[![Tsugimi catalog, live recommendations and offline learning](docs/recommendations.png)](docs/recommendations.svg)

**Implementation started · 2026-12-14 · [M1 and M2 status](docs/status.md).** Start with the [end-to-end design review](docs/architecture.md). The [original pipeline](docs/baseline.md) provides comparison cases. Its implementation and stage order impose no compatibility requirements. Owner direction is a complete anime and manga search product, reusable Python components, local use, self-hosting and a public website. Start from an empty catalog. No legacy import or export compatibility work is planned.

A reader should be able to describe a story or enter a title, narrow results by medium, open a work and follow its source. The installed CLI works offline after setup. A single web application serves local browsers, private installations and the public deployment. All clients use the same ranking engine and versioned catalog. See [source and product contracts](docs/product.md).

**Source strategy** — Reuse AniList GraphQL as the anime and manga metadata baseline. The LLM API and embedding model are open decisions. Groq and MPNet are historical references only. Add complementary sources where they improve coverage. Check allowed operations per provider during integration. AniList bulk collection requires separate authorization. A permitted supplemental feed can seed the offline index independently.

See the [AI development workflow history](workflow/README.md) for reusable process decisions and lessons across milestones.

## Search and recommendations

Treat discovery and conversational refinement as first-class outcomes. The [recommendation design](docs/recsys.md) adds C9–C13 covering query rewriting, LLM item and ranking signals, candidate generation, targeted fine-tuning and optional personalization. Evaluate modern techniques from M2 onward. Keep the lexical path as a control. No model, vendor or training method is preselected.

## Golden dataset

Review the [matched ranking and fine-tuning proposal](docs/matched-ranking-plan.md) before new teacher labeling or model runs.

Follow the [collection and experiment protocol](docs/golden-dataset.md). M1 starts with ten calibration requests and a 40-request human pilot. M2 targets 120 development requests and 120 independent sealed requests covering both media. Use pooled Recall@100 for retrieval, graded nDCG@10 for discovery ranking and Hit@1 for known titles. Compare each stage independently and end to end. Size the final study from observed uncertainty. Reserve the sealed comparison for a locked release candidate.

## Recommended first slice

Take a synthetic anime and manga sharing a title through ingest, catalog resolution, release, filtered search and browser detail view. Include a missing synopsis and a failed refresh. This tests identity, availability and reader experience before choosing an encoder. Then compare lexical, dense and hybrid retrieval on plot queries. Compare rewritten queries, seed recommendations and enriched item features against those controls.

## Proposed decisions

| Decision | Reason and cost | Reconsider when |
|---|---|---|
| D1 · One Python 3.12 package, uv lock, argparse, sqlite3, HTTPX, Pydantic, optional NumPy and encoder dependencies | Removes the Rust/Python handoff and isolates model dependencies. Typed boundary validation and static checks compensate partly for losing Rust compile-time guarantees. ML wheels remain heavy. Separate GPU environment only on demand. | Profile first. Restore a native kernel only for a measured bottleneck. |
| D2 · One writer, synchronous stages, SQLite and immutable release directories | Transactions replace bespoke queues. No broker or database service to operate. Serial calls limit throughput. | If refresh misses its window, add bounded workers behind one writer with completion accounting. Multiple writers justify reviewing SQLite. |
| D3 · Exact aliases and SQLite FTS5 baseline, hybrid challenger | Lexical search supports rare terms and missing plots. Dense retrieval may improve paraphrases but adds model and matrix costs. | Select the simplest candidate meeting relevance and resource gates. Benchmark approximate retrieval only if exact dense scans miss latency goals. |
| D4 · Source text control plus LLM signals at retrieval and ranking | Avoids requiring paid generation to test retrieval. Raw descriptions may be noisy. Summaries can omit clues or invent facts. | Select each stage independently through the [evaluation gate](docs/verification.md). |
| D5 · Explicit non-adult selection for both media | Replaces a fragile genre heuristic. Missing classification reduces coverage, especially for unclassified sources. | Owner confirms inclusion policy and how to handle unknowns before live ingestion. |

All choices are proposals. On approval record date, rationale and superseding decision IDs in docs/decisions/. Keep this table as the index.

## Planned repository and ownership

| Path | Responsibility |
|---|---|
| src/tsugimi/cli.py, config.py | Parse commands, validate settings, wire dependencies and map errors |
| src/tsugimi/contracts.py, policy.py | Pure records, fingerprints and eligibility rules |
| src/tsugimi/catalog/, migrations/ | SQLite transactions, progress, source identity and numbered schema changes |
| src/tsugimi/ingest/, enrich/ | Source adapters and summary operations, provider clients and versioned prompts |
| src/tsugimi/retrieval/ | Lexical index, optional dense index, snapshot writer and ranking |
| src/tsugimi/search/ | Reader-facing use cases, title rules, filters, fusion and detail lookup |
| src/tsugimi/recommend/ | Intent, candidate orchestration, ranking, diversity and session preferences |
| training/ | Offline dataset preparation, hard negatives, tuning and model manifests. No production dependency on training code. |
| src/tsugimi/web/ | FastAPI routes, server-rendered templates and static assets |
| tests/{fixtures,unit,contract,integration,e2e,regression}/ | Sanitized inputs, offline tests and legacy comparisons |
| evals/{retrieval,summary,agents}/ | Judgments, versioned tasks and score reports |
| scripts/, deploy/, .github/workflows/ | Shared check commands, packaging, host runbook and CI |
| AGENTS.md, .agents/skills/, docs/ | Session entry, reusable procedures, evidence, specs and decisions |

CLI and web compose operations. Operations depend on pure contracts and narrow store/provider interfaces. Adapters implement those interfaces. Keep SQL within the owning catalog or retrieval adapter and remote payloads inside provider clients. Search reads only a published snapshot. No import-time I/O. Create paths as needed after approval.

## Delivery sequence

| Phase | Work and dependency | Exit evidence |
|---|---|---|
| M0 · Review | Confirm product examples, data policy and pilot targets. | Record approval before implementation. |
| M1 · First end-to-end slice | Establish Git, package, lock, CI and contracts. Test two synthetic pages for both media. Use AniList-shaped fixtures through a lexical index, CLI and minimal browser search. Test supplemental merging. Calibrate judgments and estimate labeling effort. | Both clients find the right adaptation. Replay after interruption preserves IDs. CI catches cursor mutation. Document permitted uses and pilot coverage or flag data blocker. |
| M2 · Retrieval selection | Benchmark lexical, dense and hybrid search, then rewrites, LLM facets and reranking. Measure seed-based discovery. Build the judged development pool and reserve independent holdout groups. Validate live source capabilities and coverage. | Empty root to offline CLI results for anime and manga. Publish real data only after source gate. |
| M3 · Web and API | After M1 freeze API examples and develop UI against doubles alongside M2. Integrate M2 engine, follow-ups, editable preferences and evidence. | Browser, HTTP and CLI agree on IDs and order. Local and private deployment smoke passes. |
| M4 · Catalog and quality | Complete approved backfill and scheduled refresh. Run targeted fine-tuning and distillation experiments on diagnosed gaps. Test session preferences. | Both media meet agreed coverage and relevance. Relevant B1–B8 differences documented. Refresh and withdrawal rehearsed. |
| M5 · Public release | After M3/M4 score the locked finalist on sealed cases and rehearse deployment, load, rollback and recovery. | [Operations](docs/operations.md) and [verification](docs/verification.md) gates pass for all three profiles. |

See [component contracts](docs/components/design.md) and [agent procedures](AGENTS.md).

## Remaining decisions

Confirm provider budget, minimum plot coverage per medium, content policy, initial languages, host capacity and refresh interval. Proposed pilot uses English, CPU, manual refresh and no paid calls. No application code or live data collection during planning.
