# End-to-end design review

[![Tsugimi catalog, live recommendations and offline learning](recommendations.png)](recommendations.svg)

**Current scope.** The CLI and web app share a local SQLite search service. AniList supports single-work lookups. The private anime research index joins [Manami and MAL snapshots](mal-bulk.md). Production publication and evaluation on sealed human judgments remain open.

**Experimental ranking.** [Jina-MLP](ranking-heads.md) is the default for `scripts/experiment`. Hybrid retrieves up to 100 candidates using metadata and MiniLM. A learned MLP combines Jina synopsis similarity with metadata and quality signals. Use `--compare` to see the original hybrid order on the same candidates. The [serving path](../src/tsugimi/search.py) remains independent of research data, GPU models and checkpoints.

## Recommendation extension

The flow below defines the control system. [C9–C13](recsys.md) extend it with conversational discovery, optional learned ranking and training. Benchmark those paths during M2. Exact alias precedence applies to lookup. Similarity requests exclude all resolved reference families. The experimental CLI supports multiple references and free-text discovery. Only single-reference anime queries have a frozen ranking replay.

## Start with reader outcomes

| User action | What success means | Failure to catch |
|---|---|---|
| Enter an alternate title and select manga | Matching manga first, source and publication year visible when available | Anime adaptation wins or missing synopsis hides the title |
| Describe a plot using different words | Relevant stories in the first page, with permitted supporting details | Keyword overlap beats a much closer story |
| Search for a rare name inside a synopsis | Specific terms remain findable | Embeddings lose an uncommon token |
| Request a medium with no matches | Honest empty state with a way to clear filters | Other media silently substituted |
| Open the site during refresh | Consistent results and details from one release | Mixed indexes or withdrawn records reappear |

Initial scope uses explicit medium controls. Natural-language constraints such as “completed manga under 100 chapters” require reliable status and chapter counts. Treat those as a later structured-filter experiment. Never claim the system enforces a constraint just because the query contains it.

## Three viable systems

| Architecture | Strengths | Costs and limits | Recommendation |
|---|---|---|---|
| Live provider search with optional reranking | Minimal retained data, fresh responses and quick initial integration | Upstream recall limits reranking, network and quota on each query, no offline plot search | Useful for authorized lookups. Cannot satisfy the whole product alone. |
| Published, read-only local index built from permitted feeds | Offline use, predictable query path, same release across CLI and web, atomic rollback | Requires storage rights, refresh lag, duplicate disk during builds and explicit withdrawal handling | Pilot choice. Prove useful coverage early. |
| Always-on database with text and vector indexes plus job workers | Incremental visibility, concurrent writes and centralized filtering | Requires a service for local use or two backends, migration burden, more complex ranking reproducibility | Evaluate PostgreSQL with vector support if refresh lag, concurrency or corpus size breaks pilot budgets. |

Offline discovery depends on a sufficiently rich permitted corpus. If only lookup is available, expose the limitation and revisit scope. A live provider call cannot silently substitute for an offline index.

## Recommended flow

1. **Collect.** Separate lookup from sync. Fetch source records by medium into a staging catalog with provenance, change detection and resumable checkpoints. Validate shape before committing. Bound retention of raw responses by field permissions.
2. **Resolve.** Use verified crosswalks and stable work IDs. Merge permitted fields deterministically. Separate display, lexical indexing, embedding and third-party generation permissions. Classify exclusions per capability. A work may be searchable by title alone.
3. **Build.** Publish a compact read-only SQLite file containing display data, normalized title lookup and a full-text index over allowed aliases, genres and descriptions. Keep operational tables private. Optionally add a dense matrix over the eligible subset. Version tokenizer, text recipe, filters, ranker and model alongside data.
4. **Serve.** Validate request and pin a release. Apply policy and medium restrictions before candidate limits. Look up exact titles, retrieve lexical and optionally dense candidates, combine ranks, then load permitted details. Use the same Python operation for CLI and web. No external model or provider call required at query time.
5. **Operate.** Validate a new release beside current, run relevance and integrity checks, activate atomically and keep readers pinned. Rebuild or suppress withdrawn data immediately across every serving version. Monitor freshness, coverage and latency without storing search text by default.

## Decisions within the recommended architecture

| Boundary | Proposed first choice and downside | Alternative and decision trigger |
|---|---|---|
| Refresh | Rebuild the serving index from a committed catalog. Straightforward recovery but repeats work. | Reuse unchanged vectors by input and encoder hashes if build time dominates. Use delta feeds where available. Introduce a queue only for measured backlog. |
| Identity | Verified ID links are auditable but miss duplicates. | Fuzzy title and year matches can suggest review candidates. Automatic merges risk conflating editions and adaptations. |
| Search | SQLite FTS5 with BM25 plus exact aliases is small and debuggable. Tokenization and paraphrase recall can be weak. | Test dense-only and hybrid against the same title rules. Hybrid adds model footprint and ranking parameters. Require a measured gain and useful plot retrieval. |
| Dense index | Exact normalized dot products provide a recall reference but scan the matrix. | Compare approximate search on filtered recall, RAM, cold start and p95 at projected load if exact misses targets. |
| LLM | Start with permitted source text. Long or noisy plots may obscure themes. | Test offline summaries or tags only for observed misses. Online query rewriting or reranking adds privacy, latency and outage costs. Require separate evidence for each. |
| Interface | Shared Python service with CLI and server-rendered FastAPI pages minimizes duplicated logic. Deployment couples UI and API. | Separate frontend if complex client interaction justifies independent releases. Split services only for demonstrated scaling or isolation needs. |
| Distribution | Local wheel plus container using the same release format. Users must install assets or build them locally. | Hosted-only is easier to update but loses offline use. Distribute prebuilt data only with redistribution rights. |

## Experiments and decision order

1. Freeze examples, a small judged development corpus and a separate holdout before tuning. Keep the existing synthetic source-to-browser path through both media runnable without ML dependencies.
2. Measure exact-title plus lexical, exact-title plus dense, and exact-title plus both. Keep filters, release membership and display rules identical. Report title-only records separately. Inspect failures by language, alias, plot and rare term.
3. If plot recall is weak, compare document construction, encoder choice and fusion one variable at a time. Test LLM rewriting, facet extraction and ranking independently. Reserve summary generation for missed clues that plausibly benefit from it. A lexical prototype alone does not establish readiness for natural-language discovery.
4. Record a decision for each added stage with quality delta, latency, memory, build cost, licensing and rollback procedure. If no candidate meets the agreed floor, keep the prototype in evaluation. Do not ship the least bad candidate automatically.

See [component contracts](components/design.md), [evaluation gates](verification.md) and [release procedure](operations.md).
