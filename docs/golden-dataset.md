# Tsugimi golden dataset and experiment protocol

Use the [anime discovery pilot](anime-evaluation.md) for mood, constraint and multi-title evaluation. Keep [other media](backlog.md) separate.

**Current scope · 2026-12-16.** No human labelers are available. Use the following development protocol for C5 and C9–C13. The proposed human benchmark and its release criteria remain deferred. Record human quality as **unverified**. A passing development run cannot authorize production promotion.

## Operational evaluation without human labels

Before running a study, record a hypothesis, one change, an incumbent, a primary endpoint, a failure condition and resource limits. Pin the code, catalog, model, ordering, feature recipe, evidence fields, input hashes and split. The evaluation owner freezes the cases before scoring. A separate supervisor must be able to reproduce the result from the same inputs.

| Track | What to run now | What the result can establish |
| --- | --- | --- |
| Mechanical | Run [intent checks](intent-evaluation.md), [structural retrieval checks](benchmark-generation.md#run-the-structural-checks) and adversarial fixtures. Include missing, swapped and ambiguous titles, contradictory constraints and invalid outputs. | Exact ID and family accuracy, abstentions, errors, omissions, eligibility and exclusion violations. The 10,000 templated queries are development checks. Report perturbed cases separately. |
| Community proxy | Replay the [119 single-title development lists](ranking-heads.md#experimental-default). Test changes to retrieval separately using [fixed budgets](expansion.md). | Recovery of observed historical recommendations. Report family-level nDCG@10, Recall@10 and Recall@100, coverage, wins, ties, losses and paired 95% intervals. These do not measure reader satisfaction. |
| Blind model review | Use the controlled comparison below only after the judge passes its probes. Until then, mark it unverified. | Evidence-grounded preferences and disagreement on a specified pool. Keep these diagnostics separate from community scores and human grades. |

### Protect the comparison

- Freeze families before creating training variants. Keep paraphrases, adaptations, mirrored edges and presentation permutations together. Exclude development and reserved supervision from fitting, including reversed pairs. Log recurring candidates, sources, time windows and overlap. Disclose legacy overlap rather than claiming independence.
- Give ranking methods the same ordered inputs for an isolated comparison. Compare complete systems separately when the evidence or candidate pool changes. Freeze both outputs before reading evaluation votes. Do not use the scored suggestion edges as ranking features. A method using that graph needs a disjoint evaluation source or a prospectively withheld graph partition.
- Use a separate store for model judgments. Never convert unobserved items, parse failures or abstentions into negative labels. For the historical proxy, only observed edges with at least three recommendations contribute gain. Recall uses all supported families, including those outside the pool. A fixed pool cannot demonstrate an improvement in Recall@100 from reordering.
- Keep the 119 lists in development permanently. They have influenced design decisions. Never inspect a reserved split to select a rewrite, model or threshold. Record a new evaluation version when evidence changes.

### Blind model review procedure

1. Preselect a fixed sample per intent before viewing method scores. Include title, multiple-title, mood, exclusion and no-match cases. Capture each method's top ten, deduplicate the union by stable work ID and issue opaque per-request candidate keys. Retain the private ID map with the evaluation owner.
2. Freeze one allowed evidence packet with the original request, resolved references, constraints, candidate text, metadata and missing-value indicators. Verify field equality after rendering and truncation. Hide votes, split names, source rank, method identity and prior decisions. Use the same authorized evidence for both judges. If a model cannot fit it, reduce the shared pool before the run and record the changed scope.
3. Before rating, change a requested target with the choices fixed, rotate the same candidates, include a hard violation and a no-match case. Require correct target changes, stable remapped winners, valid IDs and explicit abstention where necessary. A failed control invalidates that judge for the study. Keep raw responses privately for diagnosis.
4. Use two isolated judge sessions with the same rubric and opposite presentation orders. Ask for a complete listwise order with brief evidence for the preferred items or an explicit abstention. Reject duplicate, omitted and invented IDs. Keep single-judge failures and conflicts visible. Record agreement on the first choice and pairwise order after remapping. Repeat with swapped order to separate position effects from judge disagreement. Shared model lineage limits independence.
5. Report valid, invalid, abstained and disputed counts by slice and preference agreement with each system on the same pairs. Do not calculate catalog recall from a top-ten union. Never reuse evaluation ballots for training or evaluate a student solely against its teacher. The supervisor independently replays ID remapping and attempts to reproduce a failure before accepting any conclusion.

### Handoff

Publish a development scorecard per evidence track with version hashes, denominators, missing inputs, cost and latency, failures and reviewer verdict. Apply the [experiment checklist](../workflow/retrospectives/01-owner-interventions.md#before-the-next-costly-run). A missing judge or private fixture is a recorded skip. Investigate leakage, candidate drift or failed controls before relying on the affected result. No combined score can substitute for an unmet release criterion.

## Deferred human benchmark proposal

Sections 1–6 retain the reader-study design, method matrix and proposed human release gates for when independent contributors become available. Keep the study inactive in the meantime.

## 1. What counts as gold

Freeze a permitted catalog revision, reader requests, the eligible works for each request and human relevance judgments (qrels). A lookup can have a known target. Discovery can have many good answers. Preserve disagreement and evidence. Neither a provider's recommendation list, a click, a generated answer nor the current production ranking establishes relevance.

Keep four collections separate.

| Collection | Source and use |
|---|---|
| Smoke | Handwritten fictional records and cases with exact expected orders. Public, deterministic checks on every PR. |
| Training | Independently sourced or generated requests, audited teacher labels and hard negatives. No benchmark labels in training. |
| Development | Human requests and judgments available for tuning and error analysis. Include the pilot after rejudging if the rubric changes. |
| Sealed test | Fresh human requests and judgments accessible to the evaluation owner only. Select configurations before submission. Retire exposed cases into development and replenish before another tuning cycle. |

## 2. How to obtain the requests

**M1 pilot.** After approval, invite 8–10 volunteer anime and manga readers, including the project owner, to supply 4–5 original English requests each. Aim for 40 accepted requests, 20 per medium. Invite extra contributions to fill gaps. If only the owner is available, run a labeled owner-only development pilot and defer generalization claims. Start collection before presenting system outputs. Use permitted catalog records to check feasibility. No account histories required.

Suggested intake prompt for readers:

> Write what you would actually type when looking for a story. For a forgotten title, describe it from memory and put the answer separately if you know it. For discovery, tell us what would make a result excellent or unacceptable. Include optional follow-up wording. Please leave out personal details and copied synopses.

Record raw wording, medium, goal, optional seed, must-have and excluded attributes, softer preferences, desired examples with rationale, answer if known, and permission to retain and share the sanitized example. Separate private answer notes from model inputs. Only explicit request text, controls and permitted conversation state reach the system. Ask the author to confirm ambiguous requirements. Keep an ambiguity track where clarification is the desired outcome.

**M2 benchmark.** Target 240 accepted human requests across development and test, including the 40 pilot requests in development. Recruit a separate test cohort where feasible. A starting budget is 48 contributors at five accepted requests each. Recruit across familiarity levels and tastes. Fill quotas with new requests rather than paraphrasing existing ones. Use the following counts **per split**.

| Primary task | Anime | Manga | Gold source |
|---|---:|---:|---|
| Exact title, alias or misspelling | 10 | 10 | Independently checked work ID and valid alternatives |
| Remembered plot or rare clue | 12 | 12 | Reader's intended work verified against evidence |
| Open thematic discovery | 12 | 12 | Multiple reader-judged matches |
| Similar to a seed, with preferences | 10 | 10 | Reader rubric and judged alternatives |
| Multiple constraints or exclusions | 10 | 10 | Verified predicates plus graded fit |
| Conversational refinement | 6 | 6 | Whole session grouped, final turn scored, earlier constraints audited |
| **Total** | **60** | **60** | **120 per split** |

Tag overlapping traits such as long-tail, new releases, alternate scripts, short descriptions and franchise confusion. Add separate cross-medium, impossible-filter and clarification challenge cases outside the 240. Establish impossible cases by checking the whole eligible scope or constructing a controlled fixture. An empty result pool alone proves nothing. Record missing intended works as catalog gaps, count them in service coverage and collect replacements for the answerable benchmark. These quotas represent test coverage, not traffic proportions.

**Later refreshes.** With explicit consent, sample successful and unsuccessful requests, reformulations and zero-result sessions. Remove identifiers, deduplicate and rejudge. Keep a time-forward cohort for new works. Preserve a versioned stable core for trends. Synthetic queries can probe missing categories or train models but cannot substitute for human test requests.

## 3. Freeze and protect the data

1. Freeze catalog membership, source permissions, normalized fields, policy, available relations and stable IDs. Methods may derive different indexes from exactly those inputs. Hide unavailable future metadata. Store reversibly linked personal details separately only if required for consent management.
2. Group contributors, conversation turns, paraphrases, seed and target franchises including adaptations before splitting. Assign connected groups together. Replace collisions or disclose shortfalls. For open discovery, keep a common searchable corpus and flag overlap of incidental relevant items. Keep test prompts, judgments and teacher derivatives out of fitting, prompt examples and negative mining. Unsupervised indexing of the shared corpus is expected.
3. Check duplicate normalized text, near neighbors and group intersections manually before sealing. Lock the test requests before tuning. The evaluation owner may complete blind judgments for final submitted runs before opening scores. Evaluate on the same qrels version.
4. Publish only authorized fixtures, manifests and aggregate reports. Keep private artifacts access-controlled outside ordinary coding worktrees. Invalidate affected versions on withdrawal and refresh every comparator together.

Proposed files under evals/retrieval/ after approval:

| File | Required contents |
|---|---|
| manifest.json | Benchmark and rubric versions, consent scope, catalog and split hashes, data cutoff, policy, eligible counts, pool contributors, qrels checksum |
| queries.jsonl | Query ID, sanitized text, medium, visible controls, seed IDs, context, task, split and grouping keys. Export only visible fields to systems. |
| judgments.jsonl | Query ID, work ID, assessor pseudonym, grade or unknown, constraint results, evidence reference, adjudication and rubric version |
| qrels.tsv | Adjudicated query ID, work ID and integer grade. Missing pairs remain unjudged. |
| runs/<run-id>/ | Ranked IDs and scores by stage, timing, failures, code revision, model and index versions, parameters, seed and resource profile |
| reports/<run-id>/ | Paired comparisons, confidence intervals, coverage, cohort regressions and promotion decision |

## 4. Find and judge relevant works

**Known intent.** Verify the supplied answer independently. Resolve remakes, alternate titles and medium before scoring. If several answers are accepted, store all IDs. Do not allow a rewrite or generated alias to see the hidden answer. A plot-identification task and a request for similar stories have different rubrics.

**Discovery.** Start with reader nominations plus the union of the top 10 from BM25, dense, hybrid and Jina-MLP where supported. Add diverse candidate sources as they become available. Include hard near misses and a seeded random sample of five deeper candidates per request from ranks 11–100 across methods. Deduplicate by work ID. Hide the contributing system, position and popularity. Randomize presentation independently for each judge. Show the request and permitted source evidence, with optional extra verification for plot details.

| Grade | Meaning |
|---|---|
| 2 | Strongly meets the central intent and all hard requirements |
| 1 | Plausible and meets hard requirements, with a meaningful soft preference missing |
| 0 | Irrelevant, contradicts the core intent or violates a hard requirement |
| Unknown | Evidence insufficient. Seek another judge or evidence. Never infer irrelevance from a missing judgment. |

A hard violation also counts as a separate system failure. Unverified mandatory facts cannot pass a strict filter. For subjective preferences, retain the requester's view and report disagreement. Have two independent readers grade the pilot discovery pool. Provide common calibration examples first. In v1 double-grade all sealed discovery cases and at least 20% of development pairs selected at random. Resolve differences with an adjudicator or the requester for preference disputes. Report pre-adjudication exact agreement, weighted kappa and unknown rate. Proposed trigger for rubric revision is weighted kappa below 0.6 or repeated 0-versus-2 disagreements. Regrade affected examples before freezing.

**Example.** For “a manga like Death Note, less supernatural, no sequels,” a verified standalone psychological manga with grounded mind games earns 2. A standalone supernatural rivalry with strong strategic tension may earn 1. An anime adaptation or confirmed sequel earns 0. Unknown sequel status requires verification. Keep these examples out of the holdout.

**Effort estimate.** At 25 unique pairs per request, 40 pilot requests with two judgments per pair give an upper planning scenario of 2,000 ratings, about 17–33 person-hours at 30–60 seconds each, plus recruitment and adjudication. Known-target checks can reduce that load. Deeper pools and long plots can increase it. Measure actual time and overlap on the first ten requests before funding the larger set.

**Pool bias.** For any challenger, complete judgments for new top-10 results across all compared runs before scoring discovery. Publish judged fraction at 10 and 100. Never compare systems using different pools. Add newly discovered positives, version the qrels and rescore every baseline. Sample deep ranks and run leave-one-retriever-out sensitivity checks. Pooled recall is approximate. For a defensible recall check, fully judge a small fixed subcatalog for selected requests and run all methods within that scope.

## 5. Test each method

Run the same query IDs, catalog and policy, with stable tie breaks and no duplicate IDs. Cap the merged candidate list at 100. Record total first-stage work and compare both fixed candidate budgets and fixed latency budgets. Report standalone results and the change when adding or removing each channel from the best development configuration. Never drop failures from averages.

| Experiment | Controlled comparison | Primary evidence |
|---|---|---|
| Lookup | Normalized exact aliases vs fuzzy title matching | Hit@1, MRR@10, ambiguous-title errors |
| Lexical and learned sparse | Field-weighted BM25 vs SPLADE-style encoder, same permitted fields | Pooled Recall@100, rare-clue Hit@10, CPU time |
| Dense and multi-vector | Frozen single-vector vs field-specific vectors vs token-level late interaction | Recall@20/100, plot misses, storage and p95 |
| Query understanding | Original vs rewrite-only vs original plus rewrite. Separately test expansion, decomposition, HyDE and one feedback pass | Additional relevant candidates, lost positives, constraint drift, calls and latency |
| Item enrichment | Raw text vs facets, summaries or hypothetical queries, one addition at a time | Recall gain, nDCG@10, unsupported features, indexing cost |
| Seed and graph | Content neighbors vs verified relation traversal vs both | Similarity-task nDCG@10, recall, franchise concentration |
| Fusion | Strongest single channel vs reciprocal rank fusion, calibrated weighting, learned fusion and adaptive routing | nDCG@10, per-query win/tie/loss, worst cohort and p95 |
| Reranking | Frozen candidate IDs and features. Compare hybrid, Jina-MLP, late interaction, cross-encoder, LambdaMART and listwise LLM scoring | Conditional nDCG@10, end-to-end nDCG@10, cost, order sensitivity |
| Fine-tuning | Frozen vs tuned retriever, ranker or rewriter. Compare human labels with and without audited teacher signals | Paired improvement on unseen groups, drift and compute |
| Diversity and session | Base vs diversity penalty, franchise caps, likes and dislikes | Relevance, distinct franchises@10, exclusion violations, requester preference |
| [Anonymous SID retrieval](onerec/experiments.md) | Frozen family split, complete catalog decoding, matched dense and shuffled-code controls | Recall@100 first. Separate retrieval gains, direct order and common reranking. |
| Future behavioral models | Popularity and item co-occurrence vs factorization, sequential and generative retrieval on chronological, consented histories | Next-item Hit@10, nDCG@10, cold-item recall and catalog coverage. Defer until histories exist. |

For rerankers, freeze the same ordered top 100 from hybrid, or all eligible candidates for smaller pools. Give every reranker and teacher identical permitted evidence and no gold labels. Record ablations separately. Report single-title, multi-title and free-text requests separately. Include “A or B” and “A and B”, reversed references, ambiguous abbreviations, mood clues and exclusions. Measure reference accuracy separately from ranking. Score once relative to the best ordering inside the shortlist and once relative to all judged positives. Count missing positives separately. Keep each selected system's own end-to-end run as a third comparison. Repeat stochastic runs at least three times with logged settings and report variation. Test LLM pair swaps and shuffled candidate order.

## 6. Scoring and release rules

- **Retrieval.** Recall@K = judged relevant IDs in top K divided by all judged relevant IDs for that query, with grades 1 and 2 relevant. Report strict grade-2 recall separately. Hit@K is whether any accepted answer appears. MRR@10 averages reciprocal rank of the first accepted answer, zero if absent by rank 10.
- **Ranking.** DCG@10 sums (2^grade − 1) / log2(rank + 1) from rank 1 to 10. Divide by the ideal DCG from the same qrels in descending grade order. Example grades [1,2,0] yield (1 + 3/log2(3)) / (3 + 1/log2(3)) ≈ 0.797. Missing returned slots contribute zero. Do not finalize scores with unjudged returned results in the top 10.
- **Denominators.** Macro-average per request within each task and medium. Primary discovery nDCG covers the last four rows of the quota table. Report known-target results separately. Where the full pool has positives but a shortlist has none, end-to-end nDCG is zero and conditional nDCG is undefined. Report the excluded count. If no gold positives exist, investigate coverage or score verified no-match and clarification tasks separately with correct abstention and false positive rates.
- **Operational.** Report cold and warm p50/p95, failures, peak RAM, disk, index time, tokens and cost per 1,000 requests on pinned hardware. Preserve query-level results privately. Compare paired differences with 95% bootstrap intervals over independent contributor or session groups, 10,000 resamples and recorded seed. Show sizes and uncertainty by slice. Small slices are diagnostic.
- **Decision.** Before seeing test scores, register one challenger, comparator, primary metric, acceptable loss margins and resource budgets. Pilot defaults for quality upgrades are +0.02 absolute discovery nDCG@10 for ranking or +0.03 pooled Recall@100 for retrieval, paired lower bound above zero, no hard-filter leaks, no more than 0.01 absolute known-target Hit@1 loss and no material end-to-end regression. Summary enrichment retains the stricter +0.03 nDCG gate. Set numerical per-medium and resource limits from pilot needs before final evaluation. For efficiency-only changes preregister noninferiority and a cost or latency improvement. Treat inconclusive evidence as a reason to keep the incumbent. Estimate required sample size from pilot variance and increase independent groups if necessary. The 240 target does not guarantee statistical power.
- **Cadence.** PRs run smoke tests and hand-calculated metric checks. Scheduled development runs compare all active methods and archive scorecards. The evaluation owner runs the sealed benchmark only for a locked finalist against the incumbent. Refresh after exposure, major catalog shifts or policy changes. Record results and rejected alternatives in a decision record.

First review artifacts after approval are the contributor prompt, ten-request calibration report, labeled pilot, pool coverage and timing report, then the frozen benchmark manifest. Do not contact contributors or start paid labeling during planning.
