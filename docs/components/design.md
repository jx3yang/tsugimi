# Proposed component contracts

Target work packages linked to [B1–B8](../baseline.md). Use the [fixture refresh](../catalog.md), [lookup adapter](../anilist.md) and [research index](../mal-bulk.md) guides for implemented interfaces. Each package owns its tests. Changes to shared shapes require a reviewed example and compatibility decision first.

## C1 · Catalog and policy | B3–B5, B7

1. Define immutable Media with stable positive internal integer id, kind (anime or manga), optional start year, english, romaji, season, description, popularity, mean_score, genres (nullable string array) and is_adult (nullable boolean). Add source_map(provider, kind, external_id text, media_id FK, source_url, rights_version) unique on the first three fields. Keep provider identity across refreshes. Map anime season year and manga publication start separately. Never invent a year for unknown dates. See [product rules](../product.md). Preserve permitted fields. Normalize whitespace, strip markup and decode entities for derived text only. Choose first nonblank English then romaji then ID for display.
2. Define policy v1. Require explicit false adult flag, exclude exact case-insensitive Hentai genre, require a permitted title for display. Require a permitted nonblank cleaned description only for plot encoding and generation. Evaluate external processing permission separately. Exclude true or unknown classification from generation and search. Record reason counts. Treat missing genres as unknown rather than a string. Confirm policy before live use.
3. Apply ordered migrations before operations. Enable foreign keys on each connection. Store media(id PK, fields above, source_hash, observed_at), arrays as JSON, runs(run_id PK, operation, config_hash, status, started_at, ended_at), pages(run_id, partition_key, page_ordinal, digest, next_cursor, row_count, composite PK on first three), and page membership as below. Only when C3 is selected add summaries(media_id FK, input_hash, recipe_hash, text, genres_json, themes_json, origin, composite PK on first three), attempts(run_id FK, media_id FK, recipe_hash, attempt_no, outcome, error_code, composite PK on first four). Index year/id. Store schema version. Reject unsupported newer schemas.
4. Hash canonical UTF-8 sorted-key JSON with SHA-256, preserve list order and nulls. Source hash covers source fields without observation time. Summary input hash covers actual cleaned title and description. Recipe covers prompt, normalization version, provider, model and settings. Popularity changes alone leave summaries reusable. Re-check eligibility even on cache hits.
5. Expose apply_page(run, cursor, items, next), get(id), iterate_eligible(scope, after_id), save_summary(result) and record_failure. Use one writer lock per data root. Transactionally upsert page and checkpoint. Never hold a transaction across HTTP. Scan in bounded ID batches. Retain permitted historical rows but build each release from IDs in a completed scope only. Add page_items(run_id, partition_key, page_ordinal, media_id) with page and media FKs for membership. Freeze writes while building. Record scope in manifest.

Example A page with ID 42 replayed after commit leaves one row and one checkpoint. A constraint error rolls back both. Missing adult status retains a catalog row with no published result.

## C2 · Source sync | B1–B3

1. Implement fetch_page(scope, cursor) returning validated items and optional next cursor. Scope includes provider, medium and optional date bounds including an undated partition. Persist opaque cursors. Reject provider errors even with HTTP 200, missing required identity, malformed pages, cursor loops, repeated IDs across distinct pages and empty nonterminal pages. A valid empty final page ends the partition. Build AniList GraphQL first. Implement lookup by media type and external ID separately from bulk fetch_page. Preserve anime season filters and map manga publication dates independently. Replay original pagination offline. Check source capabilities before any bulk request.
2. Reuse one client. Proposed defaults for both providers are 5 s connect, 30 s read, three total attempts for transient transport, 429 or 5xx. Respect valid Retry-After, otherwise exponential backoff with jitter and provider pacing. If delay exceeds run budget, stop with resumable status. Fail authentication and validation immediately. Inject clock and transport.
3. Commit through C1. Resume only a matching incomplete run with identical source settings. Restart a fresh scope if pagination drifts. Page APIs cannot guarantee a consistent upstream snapshot. Compare totals and ID differences before promotion.

Example Pages [42], [57] followed by rollover produce two members. Three 503s at page two leave 42 staged and no publication. Resume starts at page two.

## C3 · Optional enrichment experiment | B4–B7

Proceed only after a documented retrieval gap. Two sentences and tag arrays are one comparison recipe.

1. Select C1 eligible rows missing the exact input and recipe pair. Start with a single configured credential and bounded item/token budgets. No automatic key rotation. Pin prompt text asking for two sentences and arrays. Treat description as quoted data with no tool access. Send only title and cleaned description.
2. Select the LLM adapter through the evaluation in [verification](../verification.md). Define generate(title, description, recipe) returning Summary(text, genres, themes) or typed failure. Decode provider-specific responses inside the adapter, reject blank text, non-string tags, missing arrays and oversized responses. Record sentence count as a quality signal. Keep model ID configurable and capture returned model identity. Never assume a historic provider model still exists.
3. Commit success and attempt together, persist sanitized failures separately. Reconcile selected = succeeded + skipped + failed + pending across the full eligible set. Stop on budget exhaustion. Avoid blind retry of ambiguous paid timeouts, mark for review. A crash after remote success can incur repeat cost. Never promise exactly-once billing.

Example English blank and romaji Kaze uses Kaze. A valid result writes once. A missing themes field records invalid_output, writes no summary and prevents complete summary publication. A description edit schedules a new result.

## C4 · Release builder | optional dense comparison with B8

1. Read a consistent completed catalog revision. Create search.sqlite with permitted display fields, source links, normalized aliases, medium and stable IDs. Include a title lookup index and, for lexical or hybrid profiles, an FTS5 index over permitted titles, aliases, genres and cleaned descriptions. Test FTS5 availability on target builds. Verify consistency and close the standalone file without pending journal state.
2. The private [research vector cache](../vectors.md) stores IDs and normalized vectors together in vectors.npz in ascending ID order, including tag or title fallbacks. For a future plot-only release, restrict rows to the permitted plot subset. Implement encode_documents and encode_queries returning finite float32 matrices. Test a fake first. Pin input recipes, tokenizer, truncation, pooling and query settings. Batch to bounded memory, reject zero vectors and normalize for cosine. Compare source text first. Generated text is a separate recipe with explicit coverage.
3. Record release ID, scope, policy, schema, tokenizer, ranker, build revision, counts and file hashes in the manifest. Include encoder identity, dimension, ordered input digest and weight hashes only where applicable. Require nonempty display data, unique IDs, complete alias mapping and exact equality between expected dense IDs and matrix row labels. Never load pickled arrays. Follow [publication procedure](../operations.md).

Example IDs 42 and 57 share a title. Only 57 has a usable plot. Both have title entries and only 57 has a vector. A failed build leaves current unchanged.

## C5 · Retrieval and ranking

This section describes the lexical and dense lookup controls. In the separate [experimental ranking path](../ranking-heads.md), hybrid combines metadata and MiniLM similarity with quality adjustments. Jina-MLP reranks that pool by default. [C9–C13](../recsys.md) extend it for discovery. Exact title precedence and nonempty query requirements below apply to text lookup. Similar mode can use a verified seed alone.

1. Pin a verified release. Validate trimmed query length 1–500, medium and integer k in 1–100. Resolve exact normalized aliases first. Restrict all paths to the requested medium and allowed IDs before limiting candidates. Never forward raw user syntax into FTS MATCH. Tokenize and quote literal terms with a bounded term count. Handle no tokens without a syntax error.
2. For lexical retrieval use BM25 with lower raw values first. For dense retrieval use the paired query encoder, reject incompatible recipes, score normalized vectors by descending dot product in blocks. Tie-break each list by ascending ID. Start with 100 candidates per path. For the lookup hybrid use reciprocal rank fusion, summing 1/(60 + one-based rank) over lists containing the ID. Tune only on development queries. Rank exact matches first, then remaining candidates by fused score or single-list order, deduplicate, tie-break by ID and take k.
3. Return release ID, strategy and hits with ID, title, medium, nullable year, source credit, rank and match type. Keep raw scores in evaluation diagnostics. Scores across strategies are incomparable. Never silently switch a damaged hybrid release to lexical.

Example An exact alias outranks a plot-only hit. In hybrid a record ranked second on both lists scores 2/62 and beats a non-exact record ranked first on just one list at 1/61. Empty filtered scope yields no hits.

## C6 · CLI and runs | all workflows

1. Parse explicit data root and validated configuration. Wire clients lazily. See the [installed CLI](../../src/tsugimi/cli.py) for active subcommands. Proposed release management commands are tsugimi sync --source NAME --kind all, tsugimi inspect --id 42, optional tsugimi summarize --run ID, tsugimi build --run ID --strategy lexical|dense|hybrid, tsugimi verify --release ID, tsugimi promote --release ID and tsugimi search QUERY --kind all --k 10. Sync accepts --resume ID. Summarize and build use completed catalog runs. Restrict derived builds to the current frozen catalog revision. Invalidate old run eligibility after further writes to media.
2. Send versioned JSON results to stdout and sanitized events to stderr. Exit 0 success, 2 invalid input/config, 3 incomplete dependency or budget, 4 integrity/storage failure. Propagate nested failures. On interrupt stop intake, finish or roll back the current transaction and mark interrupted for resume.
3. Test fresh initialization and refresh per [operations](../operations.md). Test in isolated directories.

Example inspect returns stored 42 or explicit missing result with empty hit list. Missing provider key blocks summarize before writes while local search remains available.
