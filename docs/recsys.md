# Recommendation and retrieval design

**2026-12-15 decision.** Keep the metadata and semantic paths independently replaceable. Evaluate one change at a time on frozen evidence. Report standalone, fused and policy-adjusted results separately. Use the [head contracts](ranking-heads.md) for new ranking studies.

[![Tsugimi catalog, live recommendations and offline learning](recommendations.png)](recommendations.svg)

**Current research implementation.** In `scripts/experiment`, hybrid retrieves up to 100 candidates using metadata, MiniLM and catalog adjustments. The default `jina-mlp` combines metadata, frozen Jina v3.5 synopsis scores and catalog adjustments through learned fusion. Use `--method hybrid` for the original order or `--compare` to see both. [Multiple references](ranking-heads.md#multiple-references) and [free text](ranking-heads.md#free-text-discovery) reuse the single-title model. Both need separate human evaluation before promotion.

**Target design.** Tsugimi should support finding a known work, discovering related works and refining a recommendation in conversation. Personalized histories are an optional later feature. See the [frozen head comparison](ranking-heads.md) for the current experiments.

## Measurement

Use the [operational evaluation contract](golden-dataset.md#operational-evaluation-without-human-labels) for C9–C13. Separate candidate recall, fixed-pool ranking and full-system evaluation. Run deterministic intent and constraint checks across request types. Limit community proxy claims to supported single-title requests. Treat blind model preferences as separate diagnostics. Independent human evaluation is deferred. Behavioral models require a later temporal benchmark.

## A running acceptance case

A reader asks “Something like Death Note, but less supernatural” then adds “Manga only, and skip sequels.” Resolve the reference to a catalog work, clarify if ambiguous, carry forward the preference for psychological tension as a hypothesis and preserve the explicit preference for less supernatural content. Apply manga and sequel exclusions as hard constraints. Show the interpreted preferences so the reader can remove a bad inference. Never translate “less” into an absolute ban. If relation data cannot verify sequel status, report that limitation and exclude unverified results from a strict request. Never infer that missing evidence means a feature is absent.

A synthetic fixture should contain a strong match, a closer anime, a manga sequel, an unknown relation, the seed itself and a less relevant manga. Require the strong match ahead of the weaker one, no excluded works and a reason grounded in the supplied record. A follow-up changing the medium replaces only that constraint. This case spans CLI, browser and HTTP.

## C9 · Intent and query rewriting

The [opt-in interpreter and replay](query-rewrite.md) implement the deterministic discovery baseline below. The studio still uses the previous parser. LLM rewriting and conversational state remain proposed.

1. Define SearchIntent(original, mode, seed_ids, hard_filters, positive_preferences, negative_preferences, inferred_preferences, rewrites, unresolved). Modes are lookup, discovery and similar. Preserve the original text and provenance of each constraint. UI selections take priority. Return conflicts for clarification. Use validated enum and range predicates only. Never execute generated SQL or search syntax.
2. Start with a deterministic title resolver, structured controls and prior turn state. Benchmark one schema-constrained LLM rewrite against this baseline. Include standalone reference resolution, alternate vocabulary and negative preferences. Pass the original to retrieval in parallel. Deduplicate, cap at two additional formulations and share one candidate budget. Exact lookup bypasses generation.
3. For unresolved references or low coverage, test one extra rewrite using permitted snippets from first-pass candidates. No unbounded agent loop. Measure drift, incremental recall, calls and latency. [Research on corpus feedback](https://arxiv.org/abs/2610.10955) motivates this experiment in conversational search. Transfer to recommendations is unproven.
4. Treat catalog text as untrusted data. Validate IDs, limits and predicates against the request and available fields. On timeout or malformed output use the original plus confirmed constraints. If a required constraint cannot be interpreted, ask for clarification. No silent relaxation.

## C10 · Item signals and multi-source retrieval

- Extend C1 with optional aliases, relations, status, episode/chapter counts, dates and source evidence. Keep inferred signals in a separate versioned table keyed by work ID, field, input hash and recipe. Store value, supporting field or span, model revision and review state. A generated theme never overwrites a source fact or establishes policy eligibility.
- Compare raw descriptions against field-aware embeddings of title, plot and tags, then add LLM-extracted narrative motifs, pacing, setting and tone. Evaluate facets separately from free-form summaries. Validate cited spans and audit factual support. Missing evidence yields unknown. Keep embedding spaces separate and fuse ranks.
- Retrieve from exact aliases, lexical, dense original, rewritten queries, item-to-item neighbors of verified seeds and later collaborative neighbors. Apply the same hard constraints before each limit. Track per-channel rank, contribution and overlap. Exclude seeds by default in similar mode. Merge rewrites within their channel before fusion so repeated paraphrases cannot swamp independent evidence. Compare at fixed total candidates and latency.
- Use C5 reciprocal rank fusion as the lookup control. Compare anime similarity against hybrid retrieval before reranking. Report union Recall@100 before optimizing ranking. A [cold-start study](https://arxiv.org/abs/2606.29947) distinguishes candidate availability from conditional reranking performance. Evaluate both on the same pool and on full end-to-end traffic simulations.

## C11 · Ranking, diversity and evidence

1. Build features from lexical and dense ranks, seed similarity, facet alignment, contradictions, evidence coverage and optional user affinities. Distinguish unknown from negative. Compare reciprocal rank fusion, a compact cross-encoder scoring query and item together, and an LLM judging a small shortlist. Give each ranker the same candidates. For listwise scoring verify native outputs, markers and order sensitivity using the [architecture audit](ranker-architecture.md). Swap order to estimate bias. Check every returned ID against the supplied set.
2. Test a learned ranker such as LambdaMART once grouped relevance labels exist. Distill reliable teacher preferences into the smaller model for lower serving cost. Prioritize ambiguous examples with agreement across swapped orders and human spot checks. [Selective LLM-guided regularization](https://arxiv.org/abs/2512.21526) motivates selective supervision. Compare against human-only and unfiltered teacher labels.
3. For discovery, test maximal marginal relevance to balance relevance and novelty, plus franchise caps. Measure lost relevance and catalog coverage. Keep known-title lookup exempt. Revalidate hard constraints after ranking. Return only catalog IDs and permitted evidence. Prefer templated explanations from verified fields. Never invent an explanation to fill missing data.
4. Return ranking_version, applied_filters, optional clarifications and hits with evidence references. Retain experiment traces only on synthetic evaluation data. If a reranker fails, return the verified fused order with degraded stage indicated. An invalid index remains a readiness failure.

## C12 · Learning and fine-tuning

| Training target | Data and method | When worthwhile |
|---|---|---|
| Bi-encoder retriever | Mine difficult lexical and dense neighbors from training works. Review alternate valid answers before labeling negatives. Contrastively tune query and document towers, compare frozen, adapter and full tuning. | Low candidate recall on plot or seed queries. Rebuild the paired index after document encoder changes. |
| Cross-encoder or feature ranker | Train on grouped graded judgments and audited pairwise teacher labels. Hold candidate pools fixed for comparisons. | High recall but weak ordering. Compare with untuned scoring at equivalent latency. |
| Query rewriter | Generate constrained paraphrases from training records, audit intent preservation and fine-tune with supervised examples. Consider preference optimization using retrieval gains with penalties for dropped constraints. | Repeated rewrite failures and enough judged examples. Prefer a prompt when gains are marginal. |
| Behavioral recommender | Compare item co-occurrence, implicit matrix factorization and a sequential transformer on chronological histories. Blend with content candidates and measure new-work coverage. | Only after opted-in histories show adequate repeat interactions and coverage. |
| Generative item retrieval | Test learned semantic IDs and constrained decoding against the best hybrid system. Keep a content path for new works. | Start with [anonymous SID retrieval](onerec/README.md). Reserve session modeling for real interaction histories. Test newly arrived works separately as suggested by [temporal cold-start research](https://arxiv.org/abs/2607.21101). |

[ACL research on synthetic queries and hard negatives](https://aclanthology.org/2025.acl-long.392/) informs the data experiments. Its generative retrieval setting differs from Tsugimi's proposed bi-encoder. No fine-tuning is required to establish the first benchmark.

Split by work and franchise before generating synthetic training queries. Keep adaptations and paraphrases together. Separate validation and sealed human test sets. Use time-based cutoffs for events, features and catalog eligibility. Log dataset rights, split hashes, teacher and prompt revisions, seed, hyperparameters, base model, adapter, evaluation and matching index digest. Reject training on restricted fields or evaluation examples. Pin model, prompt, policy, feature schema and index as a compatible bundle for rollback.

## C13 · Personalization and feedback

Anonymous discovery works from the request and optional explicit seeds. Let a reader add likes, dislikes and exclusions within a session before introducing accounts. Compare a positive-minus-negative embedding profile to the query-only baseline. Downweight stale preferences and respect explicit current intent. Keep session state client-side by default and support reset.

Persistent feedback requires a separate opt-in decision. Proposed events contain pseudonymous session, request, release, displayed work IDs, positions, policy version, timestamp and action such as save, hide or click. Do not retain raw queries by default. Define retention, deletion, training exclusions and access controls before collecting data. Never label every unclicked result negative. Track exposure and position bias. Use logged selection probabilities for supported counterfactual estimates only with valid randomized exposure. Evaluate collaborative neighbors as an additional channel, inspired by [post-LLM collaborative refinement](https://arxiv.org/abs/2608.19665).

## Delivery and promotion

- **M1** freeze the running example, evidence schema and query splits. Build deterministic lookup and seed resolution with synthetic records.
- **M2** evaluate C9–C11 on the same corpus. Add one change at a time. Prioritize candidate recall, then ranking. Compare offline generated features, local inference and approved hosted calls on equal budgets.
- **M3** expose editable intent, related works, follow-ups, evidence and session reset in web and CLI. Extend the API with optional seed IDs, preferences and structured prior intent. Do not require a chat transcript.
- **M4** extend C12 beyond the current fusion fit where diagnostics justify it. Pilot session preferences. Persistent C13 and behavior-based models depend on separate approval and sufficient data.
- **M5** canary only evaluated bundles. Check [verification](verification.md) and [operations](operations.md) for fallback and rollback. Preserve an offline profile with local assets. Hosted calls require explicit configuration and permissible transmission.

The linked arXiv studies are research leads. Their results are not Tsugimi benchmarks.
