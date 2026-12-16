# Verification and evaluation plan

Routine CI runs [scripts/check](../scripts/check). Production promotion gates remain proposed. See [status](status.md) for executed checks and outstanding gates. Create a case ledger in tests/regression with ID, source revision, fixture digest, original result, candidate result, permitted delta, decision and test path. Distinguish observed, source-derived and new expectations.

## Reference comparison

Only capture relevant historical cases. Record retired paths with a rationale. No requirement to build superseded stages for parity. Use a disposable archive of the pinned commit. Keep ../LAM untouched. For Rust, add test-only harnesses in the copy for handle_response, query_year, parse_response and loaders. Replace hardcoded remote endpoints with local stubs in the copy and record the exact patch. For Python inject a fake SentenceTransformer recording model, device and ordered texts and returning known vectors. Run in a temporary working directory offline. Record toolchain, lock digests and any unresolved build failures. Never treat patched transport behavior as live evidence.

| Case | Compare | Intentional differences or failure checks |
|---|---|---|
| B1–B3 | Two years, three pages, optional fields, duplicate replay, GraphQL variables and final rows by ID | Inject 429, broken JSON, missing year and failure between write and checkpoint. No advanced cursor on failure. Preserve null versus empty before legacy flattening. |
| B4 | Repeat nine-row SQL probe exactly. Then assign explicit false flags to all for candidate policy. | With permitted titles and plot processing, candidate plot eligibility before cache should be 1,6,7,8,9. Add unknown and true flags separately. Blank summaries never qualify as current. |
| B5–B7 | Fixed completion envelope, nested JSON, title choice, arrays and stored ID. Delay last worker in reference harness. | Check malformed envelope, comma-bearing tags, quota stop and input edits. Candidate persists every success and reports failures even if legacy drops them. |
| B8 | Pair IDs with vectors before sorting. Compare encoder input strings and fake vectors exactly. | Reject mismatched counts, NaN, duplicate IDs and interrupted publication. For real same-revision comparisons normalize both, propose cosine ≥0.999 per row on CPU. Record hardware and drift. |
| C5 new | Hand-computed ranking, ties, k greater than corpus, empty query, mismatched cache | No historic ranking oracle. Use judgments below. |

Normalize only volatile timestamps, temporary paths and run IDs. Preserve multiplicity, error class, nulls and ordering where contractual. Repeat captures twice. Unexplained differences in retained contracts block release. Keep synthetic expected results in version control so routine CI needs no sibling checkout.

## Automated gates

- Unit tests cover mapping, policy, hashing, retries with fake time, cache invalidation, normalization and ranking. Generate edge cases for pagination and row/vector permutations.
- Integration tests use temporary on-disk SQLite, migrations, local HTTP doubles, actual array serialization, concurrent reader during promotion, interrupted writes and read-only permissions. Deny outbound traffic in offline jobs.
- Pull requests run locked install, Ruff format and lint, mypy, offline pytest, wheel build and clean-install CLI smoke on Python 3.12 and 3.14. Add migration and spec checks as the release pipeline lands. Exercise sync → inspect → build → verify → promote → search and the optional stub summary branch when implemented. Require zero failed required checks and no unexpected skips. Seed a lost-page mutation to validate CI at M1.
- Protected candidate jobs verify cached real CPU weights for dense profiles, run the full ledger, dependency audit, performance, recovery and quality gates. Live canaries require approved quota and data use. Never expose secrets to fork jobs. Report skipped live checks explicitly. Add one failing fixture per confirmed defect before fixing.

## Retrieval comparison

Before model selection establish a lexical baseline. Compare title plus BM25, title plus dense and title plus hybrid per [C5](components/design.md). Require 100% exact-match precedence on curated alias cases, zero filter violations, successful title-only lookup, literal punctuation handling, deterministic fusion and consistent release IDs across detail navigation. Exercise refresh during browsing, withdrawn IDs, unavailable FTS5 and corrupted dense assets. Verify a lexical-only deployment runs offline without ML dependencies.

Set minimum plot nDCG, coverage, p95 latency and peak memory budgets before opening the holdout. Choose on development results, validate once on holdout and record rejected alternatives. If tuning resumes after seeing holdout results, reserve fresh judgments for final validation.

## Model selection

Choose embeddings and generation independently. First compare at least two embedding candidates on identical descriptions and queries. Include an offline CPU option. Evaluate hosted alternatives only where transmission of catalog text and queries is permitted. Compare retrieval quality, licensing, latency, memory and cost. Build a separate snapshot per encoder and reject mismatched query encoders even at equal dimensions.

Only for demonstrated gaps, hold the selected retrieval configuration fixed and compare optional LLM APIs on the same records against the description-only baseline. Measure factual accuracy, valid response rate, cost and retrieval impact. Record decisions separately. Groq and MPNet carry no selection preference.

## Retrieval and generation experiment

Use the [operational evaluation contract](golden-dataset.md#operational-evaluation-without-human-labels) now. Keep exact fixture assertions, historical recommendation recovery and blinded model preferences in separate reports. Test hypotheses on development data only. The human quality and sealed release checks below remain open until independent labels exist.

Report nDCG@10, Recall@10, Recall@100, known-title Hit@1 and MRR@10, per-category misses, coverage, cold/warm p50 and p95, peak memory, build time, provider tokens and cost per 1,000. Run repeated timed queries on the agreed host with corpus and model hashes. Proposed enrichment threshold is ≥0.03 absolute nDCG gain, no known-title hit-rate loss, full coverage and approved cost. Review paired query deltas and bootstrap uncertainty. Keep source text if inconclusive. Agree minimum useful absolute quality and resource limits before pilot.

For each prompt/model change, blind-review at least 20 paired summaries for unsupported facts, omitted clues, two-sentence instruction and relevant tags. Include adversarial descriptions. Require no critical fabricated plot points, no invalid persisted outputs and report all rejected attempts. Use model suggestions for hard negatives and failure clustering. Humans own relevance labels and approval. No live generation as a deterministic test oracle.

Replay agent procedures in clean worktrees on a seeded cursor bug, stale cache bug and swapped ID mapping. Track model, instructions revision, hidden assertions passed, unrelated files and accuracy of reported checks. Require all seeded regressions caught, no scope violations, invented results or secret disclosures. Retain failing examples for skill revisions.

## Complete product gates

- Verify a lookup-only AniList configuration rejects bulk sync before network I/O. Join a supplemental alias by verified ID, preserve the primary title and prove repeated sync creates no duplicate. Conflicting content flags must exclude the record. Removing the supplemental source must remove its alias from the next snapshot.

- Deferred human gate. Target 60 sealed requests per medium including title cases, plus cross-medium challenges. Report metrics separately so anime volume cannot hide weak manga coverage. Test unknown publication year and identical external IDs across media. Establish a minimum eligible count and plot coverage per medium before accepting a provider.
- Contract-test pagination, refresh, deletion and field restrictions using authorized synthetic provider shapes. Use B1–B8 only as historical comparisons. Add the unrelated book fixture from [product contracts](product.md) to guard reusable package boundaries.
- Run browser tests with Playwright against packaged web and fixture snapshots. Assert CLI, API and HTML results agree, including title precedence, filters and ties. Cover keyboard flow, escaped markup, invalid requests, missing works, unavailable snapshots, overload and absence of sensitive logs.
- Smoke-test offline installation with preloaded assets, private Compose startup and public proxy in staging. Validate TLS configuration, readiness, resource limits and rollback under concurrent searches. Block release on removed data reappearing, cross-medium leaks or a failed deployment profile.

## Recommendation gates

In the prepared local research checkout, run `scripts/experiment --benchmark` to replay the [Jina-MLP default](ranking-heads.md) and original hybrid on 119 single-reference development queries. Require identical ordered pools of 100 and prediction parity within the replay tolerance. Use `--fresh` for live CUDA scoring. This regression check uses community signals. For multi-title and free-text discovery, check semantics with adversarial fixtures and use blind model review only after judge validation. Leave reader relevance unverified. Check every reference franchise is excluded, reversing alternatives preserves results and explicit constraints survive query expansion.

Use the [C9–C13 fixture](recsys.md) now. Defer independently human-judged multi-answer tasks. Stratify by lookup, vague plot, similarity, negative preferences, follow-up, new work and niche titles. Compare original-only, rewrite-only and combined requests, then vary item features, ranker and diversification independently. Freeze total candidates and measure per-stage latency and cost.

| Stage | Evidence required |
|---|---|
| Intent | Constraint retention, negation and reference accuracy, clarification rate and drift. Zero hard-filter violations in curated tests. Invalid rewrite, injected catalog instructions and timeout must preserve confirmed filters. |
| Retrieval | Recall@100 over judged relevant sets, unique wins per channel, overlap and zero-hit rate. Audit unjudged results and separate missing catalog coverage from retrieval misses. |
| Ranking | Compare nDCG@10 on fixed pools and end to end, MRR for known targets, franchise diversity, long-tail coverage and order-swap bias. Block invented IDs and unsupported factual explanations. |
| Training | Verify franchise and temporal splits, audit synthetic negatives, compare frozen and tuned variants under equal budgets. Reject holdout leakage, incompatible indexes and unexplained cohort regressions. |
| Personalization | Compare query-only, explicit seeds and session profile. Verify reset, no cross-session leakage and opt-out. For later online tests predeclare satisfaction or saves, abandonment, latency and safety guardrails. |

Require a recorded baseline, paired confidence intervals, per-medium results and approved latency, cost and quality budgets for every promoted stage. The summary threshold above applies only to that experiment. Treat human judgments as primary. Independent LLM judges can flag disagreements for review.
