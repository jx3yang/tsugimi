# Product and data contracts

Owner direction covers local, private and public use from one Python codebase. The [search service](../src/tsugimi/search.py) and [HTTP routes](../src/tsugimi/web.py) implement the local slice. These contracts also describe planned public deployment and discovery features. The [experimental Jina-MLP default](ranking-heads.md) runs separately in the research CLI.

## AniList first, with supplemental sources

[AniList terms](https://anilist.gitbook.io/anilist-apiv2-docs/docs/guide/terms-of-use) expressly prohibit mass collection. Reuse the original GraphQL integration for permitted lookups. Keep lookup and bulk sync as separate capabilities. Enable mass ingestion from AniList only with explicit permission. Where necessary, seed the offline catalog from a licensed feed and keep AniList available for permitted interactive queries. [Wikidata data access](https://www.wikidata.org/wiki/Wikidata:Data_access) and [licensing](https://www.wikidata.org/wiki/Wikidata:Licensing) make structured data a candidate for identifiers and relationships. Evaluate bounded API lookups and bulk dumps for their respective workloads. Do not assume linked articles, images or synopses share the structured data license. The [MAL snapshot](mal-bulk.md) supplies partial anime synopsis coverage for local research. Public plot sources and manga coverage remain open.

1. Record provider, date checked, evidence, attribution, quotas, permitted caching, retention, local distribution, public display, commercial scope, derived vectors, third-party inference and deletion obligations per field. Disable uses without permission. Treat downloadable snapshots separately from hosted search. Support local ingestion using the operator's own authorized access where required.
2. After permission, sample at least 50 anime and 50 manga across eras, formats and popularity. Measure title and alias coverage, usable English plot length, classification, duplicates, date gaps and eligible fraction separately. Estimate full backfill time, recurring cost and freshness. Reject a metadata-only source as the sole basis for plot search.
3. Map each provider identity to a stable internal ID. Keep adaptations, editions and sequels distinct. Match across sources only by verified crosswalk, flag ambiguous titles for review. Keep field-level origin and usage rules when combining sources. Prefer permitted AniList values for shared fields. Fill missing fields from verified supplemental records, union aliases and retain conflicting values with their origins for review. Never let an unknown or conflicting classification override an adult flag. Recompute the effective record after source withdrawal.
4. Test a clean backfill, no-change replay, changed plot, disappearance, withdrawal and provider outage. Require a reviewed coverage report for each medium. If plot rights or classification prevent viable coverage, resolve sourcing or policy before public rollout.

## Reusable Python boundaries

Keep one distribution initially. Separate general-purpose logic from Tsugimi policy via typed inputs. The ingestion runner accepts a page reader and transactional sink. The [retrieval protocol](../src/tsugimi/contracts.py) returns ordered IDs for a query, medium and limit. Dense retrieval takes eligible Document(id, title, kind, text) records and an encoder. The application supplies match evidence. A Tsugimi service supplies content rules, title matching, display records and attribution. Neither generic component imports the web framework, Tsugimi database schema or anime-specific enums. Validate reuse with a tiny unrelated book catalog fixture and an in-memory sink. Extract a separately versioned package when a second project needs independent releases.

## C7 · Search service and HTTP

1. Keep one application service shared by CLI, FastAPI and browser views. Normalize title queries with Unicode normalization, case folding and whitespace collapse. Use [C5 ranking](components/design.md) for every client. Include title-only works in exact lookup. Pass the release ID into detail links. Serve that version if still authorized and available, otherwise return 410 with a refresh action.
2. POST /v1/search accepts JSON query (1–500 trimmed characters), kind (all, anime, manga) and k (default 10, range 1–100). Return release ID, strategy and ordered hits with ID, medium, title, nullable year, match type, rank and source credit. GET /v1/works/{id} returns permitted details and attribution. Version the OpenAPI contract and reject breaking changes in CI.
3. Return empty hits for empty filtered scope, 422 invalid input, 404 unknown work, 429 overload at the edge and 503 absent snapshot. Use stable error codes without provider payloads. Liveness checks process health. Readiness requires a verified snapshot and any encoder required by its manifest. No public refresh endpoints.

### Discovery extension

Extend POST /v1/search with optional mode, seed_ids, preferences and structured prior intent per [C9–C13](recsys.md). Allow an empty query only for similar mode with a valid seed. Validate references against the same release. Return applied constraints, ranking version, permitted evidence and clarification state. Render editable filters, related works, follow-up input and reset. Share this contract with the CLI. No persistent account required.

## C8 · Browser experience

Use FastAPI with Jinja templates, minimal CSS and progressive enhancement. Share service calls with C7. Avoid a separate JavaScript build until interaction requirements justify it. Build search form and medium selector, ranked result cards, work details and source links. Show release freshness, empty results, unavailable service and retry states. Escape provider text, validate outbound links and omit unlicensed images. Keep queries out of URLs and analytics by default.

Example A manga and its anime adaptation share a title. Searching that title with manga selected shows only the manga. Opening the result shows its publication year or an unknown label and correct attribution. An invalid query preserves the form and focuses an accessible error. Verify keyboard navigation, mobile layout and no-JavaScript submission.
