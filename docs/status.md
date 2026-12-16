# M1 and M2 · Integration status

## Current · M2 multiple references · 2026-12-15

[Multi-title comparisons](ranking-heads.md#multiple-references) support alternatives or blended similarity. Verified both orders of Attack on Titan or Death Note on CUDA. Each returned the same top ten for each method. The 119 single-title lists and cached predictions still reproduce. Next evaluate multi-title queries with independent labels and measure score calibration across references.

## Previous · M2 discovery · 2026-12-15

[Experimental free-text discovery](ranking-heads.md#free-text-discovery) accepts requests without a reference. Verified the chill and comfy query on CUDA and reproduced the 119 cached reference comparisons. Local semantic checks passed (489 passed, 3 skipped), minimal 3.12 checks passed (461 passed, 17 skipped), and all 17 research CLI tests passed. Next collect independent mood judgments before making quality claims.

## Previous · M2 experimental reference lookup · 2026-12-15

See [lookup scope and verification](ranking-heads.md#reference-lookup). Live GPU comparisons resolved Takopi, Saiki Kusuo, My Dress-Up Darling and Classroom of the Elite. The 119-list cached replay retained identical retrieval and predictions within tolerance. The [tokenizer audit](ranker-architecture.md) confirmed the release IDs with the Mistral patch disabled. Offline checks passed on 3.14 (486 passed, 3 skipped) and minimal 3.12 (458 passed, 17 skipped), plus all 14 experimental tests in the model environment. Next measure reference selection separately before automatic semantic rewrites. No serving or snapshot change.

## Previous · M2 experimental default · 2026-12-15

Use [the Jina synopsis + metadata MLP](ranking-heads.md#experimental-default) for new single-reference ranking experiments. Run `scripts/experiment --compare "anime like Frieren"` for live results or `scripts/experiment --benchmark` for paired development replay against hybrid. Reproduced 119 original retrieval lists. nDCG@10 rose from .3137 to .4300 and Recall@10 from 24.98% to 32.54%. The experimental resolver also accepts unambiguous multiword title prefixes. Verified “give me animes like saiki kusuo” against the 2016 series on both rankers. Retain learned linear fusion as a challenger. No serving change.

## Previous · M2 independent heads and fusion · 2026-12-15

Read [the study and replay commands](ranking-heads.md). Use separate metadata similarity, semantic similarity, adjustments and learned fusion for new experiments. F4 remains frozen without synopses. The owner subsequently requested a distinct description-only semantic path. The full F4 released Jina rerun improved original-order nDCG from .1027 to .1724 but retained only 28/119 winners under reversal. The metadata baseline improved by removing the genre boost. On 119 development requests the small MLP with Jina synopsis similarity reached .4300 nDCG@10 and 32.54% recall, compared with .4071 and 30.31% without plots. Jina linear fusion reached .4251 and 32.85%. The choice between learned linear and MLP fusion remains open. Only the fusion models were fitted. Serving and sealed tests are unchanged.

Next validate the chosen metadata weights and fusion on independent families with stronger blind judgments. Test description models on matched theme and tone differences among close metadata neighbors, including hard negatives. Keep disagreements and missing description flags. Preserve the native LightOn audit task.

## Previous · M2 architecture audit · 2026-12-15

Read the [model audit and diagnostic commands](ranker-architecture.md) before resuming. Jina cosine replay matched both archived variants on one pool. Exclusion failed 6/16 controls and the proposed richer encoding exceeds the public query cap in 8/119 pools. The LightOn pilot has finished. Both versions chose A in 273/300 quartets, with zero changed winners. No new training. Next verify native bracketed numeric LightOn generation and lossless Jina input handling. Keep the holdout closed.

## Previous · M2 decoder validation · 2026-12-15

The [decoder diagnostic](matched-pilot.md#decoder-acceptance) rejected the released Qwen direct permutation format. Preserve both the failed readout and generation results as diagnostics. No further scaling or promotion of those configurations. The 20-case GPU run failed the model acceptance criteria as intended. Focused tests passed (111 passed, one optional module skipped). Next compare candidate-conditioned scores and a native listwise decoder with exact-title, exclusion, query sensitivity and rotation checks. Protect the holdout.

## Previous · M2 matched pilot · 2026-12-15

Read the [supervised experiment record](matched-pilot.md) and [fitting plan](matched-ranking-plan.md). Integrated 1707096 for the candidate builder and 2d90afc for shard grading. The 20,000 synthetic intents and 16,000 training pools are local. Five training queries have no full catalog match and are excluded from ranking supervision. Both Qwen3.5 and LightOn completed supervised one-step GPU pilots on four training queries, with independent adapter and label checks. This does not establish ranking quality. Do not resume the mismatched experiments or synopsis work.

The GPU diagnostics use the first three of 119 historical lists. The independently reviewed Qwen comparison shows strong slot preference. See [results and rotation checks](matched-pilot.md#paired-qwen-results-on-the-first-three-diagnostic-requests). LightOn prediction and automatic review were in progress at this checkpoint. Only released and adapted predictions on the same cases are comparable. The mixed-intent shard passed independent review with 20 agreed quartets. Before larger training, address all-tied groups, secure independent validation grades and check longer inputs on the 8 GB device. Keep the full experiment separate from the four-query verification pilot.

Local checks passed for both Python versions, including wheel install and smoke checks. Python 3.14 with semantic extras passed 463 tests with one optional module skipped. Python 3.12 minimal passed 437 tests with 13 skips. The separate student environment passed all nine optional CPU model contract tests. Use `scripts/matched-diagnostics` to resume scoring if interrupted. Read .tsugimi/review-{q,l}.json before trusting the corresponding scores.

## Previous · M2 matched ranking · 2026-12-15

Start with the [approved plan and per-model tuning recipes](matched-ranking-plan.md) at b68979b and [verification record](matched-verification.md). Integrated through 51ef894 plus the request inventory. The independent supervisor passed the card, teacher, grouping, split and integrated checks after two corrections. Local `TSUGIMI_CHECK_SEMANTIC=1 scripts/check` passed 426 tests, lint, formatting, mypy and clean wheel smoke checks.

The 119 diagnostic pools are for verification only. The archived request dry run yielded 2,257 train and 200 each validation and test, with no reference queries in either evaluation split. No matched labels or training runs yet. Next partition families before constructing more queries, add semantic duplicate checks, and verify identical evidence through the model wrappers. Keep the old Qwen 4B job stopped and synopsis work paused. Historical results below are for diagnosis.

## First parallel implementation · 2026-12-14

- **Catalog** · [Full synthetic refreshes](catalog.md) support resumable runs, changed records, removal from current results and stale-run protection. AniList lookup has an injected transport exercised with mocks. Production access, purging, rights and provider identity remain open.
- **Retrieval** · [Exact cosine, reciprocal rank fusion and exact aliases](retrieval.md) now run side by side with lexical search in offline experiments. The UI and normal search CLI continue using lexical retrieval. Synthetic term counts exercise the vector pipeline. No real weights were evaluated.
- **Evaluation** · [Blind pooling and leaderboard replay](experiments.md) use a pinned release and reject unjudged top-ten results and sealed splits. Review cases and real relevance judgments are still needed.
- **Integration** · Local scripts/check passed 78 tests, formatting, lint, mypy and clean wheel install under Python 3.14.4. The web client dependency warning remains. The six-query comparison checks mechanics only. Next qualify a permitted corpus, calibrate ten human requests and validate versioned local model weights before measuring gains.

## Previous M1 checkpoint

The owner authorized implementation after plan review on 2026-12-14. Use synthetic source pages for the first CLI and minimal browser path. Live collection, recruitment and paid calls remain separate. M3 expands the interface. M1 smoke data verifies mechanics only. The human pilot still needs contributors and a permitted catalog.

## Review and scope decisions

- C1/C2 use three synthetic pages and a fixed supplemental alias. The adapter accepts an AniList-shaped subset. The staging database supports interrupted replay of one input. Separate run identity, a persistent cross-provider ID map, field-level permissions, source removal and live lookup are needed before real ingestion. The synthetic ID mapping encodes medium and fixture ID. Do not migrate it as the production identity scheme.
- C4–C8 use one SQLite FTS5 snapshot and a checksum pointer. CLI and web share title lookup, weighted BM25 and filters. This deliberately brings minimal web work into M1. Stale detail links request a fresh search. Checksum verification currently reads the entire file on each request. Move that check to release loading before scaling. Atomic rename protects readers from partial files. Power-loss durability, multi-version rollback and production deployment remain future work.
- The M1 search adapter has no dense, generative, graph or behavioral dependencies. C9–C13, seed resolution and a licensed gold corpus are pending. Human assessment timing and agreement cannot be inferred from synthetic tests.

## Evidence · 2026-12-14

Local Python 3.14.4, uv 0.13.15. The first test failed on missing lam.catalog. The completed scripts/check run passed formatting, lint, mypy, 11 tests and a clean wheel install. The web test client stalled in the sandbox and passed outside with uv offline. Starlette warned about the httpx test client dependency. A temporary loopback server returned ready and filtered HTML, then was stopped. No graphical browser inspection, Python 3.12 run or hosted CI run yet.

A disposable copy with the page continuity check loosened failed test_restart as intended. Six fictional lookups produced 1.0 for each smoke metric. These are mechanical assertions. Next implement isolated catalog refresh runs and provider capability checks, then exercise a controlled retrieval comparison. The human pilot and allowed source scope remain open.

## Experimental decision provider · 2026-12-14

[TypeSafe Jev rehearsal](experiments.md#experimental-typesafe-jev-decisions) is available only in evaluation tooling. Local verification passed 91 tests including 13 new mock-based cases, lint, typing and package smoke. No live Jev calls, cost measurements or quality claims. The existing Starlette test-client warning remains.

## Local migration · 2026-12-14

The main checkout is tsugimi. Sibling worktrees are tsugimi-catalog, tsugimi-eval and tsugimi-retrieval. Preserve the original LAM reference. Recreated the local environment from the lockfile, verified a demo search and passed 91 tests, lint, typing, formatting and clean wheel installation. The existing Starlette deprecation warning remains. Target a public jx3yang/tsugimi repository after authentication is available. Only main is intended for initial publication.

## Local MiniLM milestone · 2026-12-14

The [first pinned CPU experiment](retrieval.md#local-minilm-trial) now works through the CLI, HTML and API with --minilm. The default profile stays lexical. Verification passed 94 tests with one expected model skip in the lightweight environment, then all 95 tests with semantic dependencies and local weights. Both configurations passed lint, typing and a clean base wheel install. Real catalog acquisition and independent human evaluation remain pending. Publication is deferred while local work continues.

## Anime acquisition · 2026-12-14

The catalog agent verified a single live AniList lookup for Cowboy Bebop and the lead integrated the CLI. [Offline pilot](anilist.md#offline-anime-pilot) indexed 16 selected Manami titles in .tsugimi/pilot with source links and tags. The alias Attack on Titan resolved to Shingeki no Kyojin. Hybrid search for space bounty hunters returned Cowboy Bebop first. These are functional examples. The semantic verification suite passed 115 tests. Classification and permitted plot coverage remain the next data blockers.

## Public code and local research · 2026-12-14

Published main to [jx3yang/tsugimi](https://github.com/jx3yang/tsugimi). The hosted clean install exposed an offline dependency cache assumption. Both Python jobs passed after separating locked dependency installation from offline wheel installation.

- C1–C3 · The [local research CLI](../README.md#local-research-and-blind-review) indexed 18,749 distinct candidates from the pinned archive. Trigun resolved exactly. Unknown classification keeps the research database outside the web catalog.
- C4–C5 · Added [plot evidence](plots.md) to all 16 pilot works, including 11 franchise excerpts. Local release 66bb3d49 produced 64 credited cards in ignored .tsugimi/review-01 for four synthetic queries across lexical, MiniLM and hybrid. No labels or effectiveness claims.
- C7–C8 · Work details disclose spoiler risk and source scope. [Local blind review](annotation.md) supports resuming and revising grades. Semantic scripts/check passed 147 tests, lint, formatting, types and installed wheel smoke. Browser screenshot verification remains unavailable due to missing Chromium libraries.
- Next · Verify a classification source and adaptation identity on a small sample before expanding. Collect independent human requests, calibrate the grade rubric and adjudicate disagreements before comparing nDCG@10. Keep acquired content and grades private.

## Bulk metadata · 2026-12-14

C1–C4 · [Rebuild steps and gap counts](mal-bulk.md#build-the-local-research-index). Downloaded and verified both MAL snapshots, the [companion anime and manga archive](companion.md) and [Wikidata links](crosswalk.md). No provider data was published. The local research database now contains 18,313 works and 15,662 synopses. SQLite quick_check passed. A description-only FTS query for Ryuk matched Death Note. A broad BM25 search for Ryuk Yagami ranked another work first. Retain this as a diagnostic for retrieval evaluation. The web pilot remains at 16 titles.

The semantic suite passed 162 tests and installed wheel verification. The [paced downloader](acquisition.md) completed two live Kaggle discovery queries and skipped both on replay. Next review the 43 candidate links for missing plots and investigate additional identifiers for unmatched titles. Metadata coverage remains separate from publication clearance and human relevance review.

## Recommendation baseline · 2026-12-14

C4–C5, C9–C13 · [Ranking](retrieval.md#recommendation-ranking) now resolves reference titles, excludes their inferred families and applies discovery filters. Reversed the initial upcoming exclusion after owner feedback. One competitive preview can appear per ten results, normally from rank six. The original Attack on Titan request moved from ten same-franchise BM25 hits to zero. The inferred family contains all 22 works found by checking English and Japanese title aliases. A translated crossover regression protects against joining two unrelated parent franchises.

The [synthetic benchmark](benchmark-generation.md) is frozen locally at .tsugimi/benchmark.jsonl. Four workers evaluated 10,000 cases in 67 seconds including startup. All 1,500 lookup targets ranked first. Of 8,500 recommendation requests, 2,135 showed an upcoming title (1,293 similarity and 842 discovery). No empty responses, detected family leaks, duplicate families, constraint, label or placement violations. The report is .tsugimi/preview-results.json. Local semantic scripts/check passed 187 tests with formatting, typing, lint and installed wheel verification. Human relevance remains unmeasured. Next compare BM25, metadata similarity and semantic retrieval on independently graded requests, auditing aliases, franchise boundaries and entry points separately.

## Semantic experiments · 2026-12-14

[Commands, tradeoffs and evidence](semantic-evaluation.md). Built 18,313 × 384 MiniLM vectors in .tsugimi/vectors.npz and nine local Qwen records in .tsugimi/enriched-v2.jsonl. The research CLI accepts --method dense or hybrid, --enrichment and --cross. Both semantic methods passed the full structural suite. The corrected ten-target development test favored hybrid. The cross-encoder remains experimental. Semantic scripts/check passed 226 tests and clean install. Base CI runs on 3.12 and the 3.14 job installs semantic dependencies without downloading model weights.

Frozen local rankings are .tsugimi/rankings-v2.jsonl. Use .tsugimi/compare-v2/pool.jsonl for the 358-card review. The UI returned HTTP 200 and missing grades prevented scoring. Human judgments and independent requests remain pending. Next inspect the dungeon-cooking miss, validate expansion choices with reviewers and collect independent labels before training or changing defaults. No raw acquisition data, model files or human judgments are committed.

## Community evidence · 2026-12-14

[Reproduction and limitations](feedback-sources.md#local-pilot). Local ratings archive, aggregate suggestions, 1,418 weak observations, and a seven-pair teacher diagnostic remain ignored. Review .tsugimi/community-report.json and .tsugimi/triage.jsonl. The 119-seed community comparison found no clear hybrid advantage. The teacher failed its controls and supplied no training labels. Human review is outstanding. The optional [English stemmer](semantic-evaluation.md#optional-english-stemming) improved one miss with mixed aggregate impact. Semantic scripts/check passed 246 tests. No LAM edits.

## Learned ranking and independent review · 2026-12-14

M2 · C5 and C9–C13. Starting from 1ec39f5, [the learned ranking experiment](learned-ranking.md) reached dae5e48. The local run is .tsugimi/fit-v2. The audience cache and 2025 directed pairs remain private. Two independent fits produced identical ranking files. On 119 development queries the collaborative change from hybrid was +0.0042 with a 95% interval spanning zero. On 441 additional families binary recovery dropped by 0.0154. No serving changes. The [candidate audit](ceiling.md) found 69.0% recall at 100.

The private .tsugimi/fit-review-v3 directory contains 2,794 aligned candidates in two independently shuffled queues and a separate teacher input. Both queues loaded. [Adjudication](adjudication.md) rejected the missing grades. Real reviewers and independent requests remain outstanding. The [larger local teacher](teacher.md) failed both off-topic Attack on Titan controls. See .tsugimi/triage-v2.jsonl. Neither teacher supplied accepted labels. Next compare an independent candidate generator with the existing hybrid top 100, freeze new real requests and validate human agreement before promotion.

Final local verification ran TSUGIMI_CHECK_SEMANTIC=1 scripts/check with 281 passing tests, Ruff, mypy and a clean installed-wheel smoke test. The private catalog and experimental model caches remain outside the published code.

## Listwise ranking and teacher distillation · 2026-12-14

M2 · C5 and C9–C13. The RTX 5060 ran all 37 layers of [Qwen3 8B](listwise.md) but reversing inputs reversed the full ranking. Reject those labels. The owner chose [GPT-6.3 Astra Codex agents](distillation.md) for teaching. Two distinct agents ranked 24 training requests each. The local .tsugimi/distill-v1/students directory holds both fitted rankers, the frozen rankings and transfer report. The audience-aware student with hybrid fallback improved historical suggestion recovery. Keep production defaults unchanged. Next test matched alternative supervision and evaluate independent human requests. Full semantic scripts/check passed 302 tests and the wheel smoke check.

## Fine-tuned language model students · 2026-12-14

M2 · C5 and C10–C13. The [versioned training runbook](llm-student.md) replaces linear models as the student workflow. Run scripts/student from the root. The local teacher files are in .tsugimi/distill-v1, prepared inputs in .tsugimi/lm-v2 and final adapters in .tsugimi/qwen3-letter-v2 and .tsugimi/qwen3-relevance-v2. Both restored successfully. Live query replay worked. Neither beat hybrid on observed-vote nDCG. Keep serving unchanged and address order sensitivity before promotion. Human evaluation is outstanding.

## Matched teacher audit · 2026-12-14

[Audit and replay](teacher-audit.md). Completed 119 paired teacher rankings with 117 stable. Private results are in .tsugimi/teacher-audit/metrics.json and .tsugimi/qwen3-rotate. Teacher vote nDCG@10 reached .3657. Moving training preferences four slots shifted the letter student's preferred positions accordingly. Prioritize balanced presentation, more independent requests and human calibration. No serving changes.

## Expanded student inputs · 2026-12-14

The [training pool](training-pool.md) in .tsugimi/scale-v1 contains 10,898 distinct requests and 87,184 balanced presentations. The 10,000-query benchmark remains separate. Teacher inputs and rankings are in .tsugimi/distill-scale. Audit and byte-for-byte rebuild passed. Full local verification passed 317 tests and the installed wheel check. No new checkpoint or serving change. Next compare balanced teacher-only and mixed training on the same held-out queries and rerun the position diagnostic.

## Student supervision experiments · 2026-12-14

M2 · C5 and C10–C13. See [runbook](student-experiments.md). The first ten paired batches of .tsugimi/teacher-queue-v1 yielded 318 accepted requests and two disagreements, bringing .tsugimi/teacher-export-v1 to 1,216 teacher queries. Frozen .tsugimi/paired-v1 has 128 matched requests, with 2,144 of 2,500 preferences shared. The separate .tsugimi/arms-v1 changes request mix as well. All six subsets passed audit. Full local verification passed 331 tests and the wheel check. Keep generated answers local. Collect later batches to a fresh path.

## Completed mirrored grading and six GPU runs · 2026-12-14

M2 · C5 and C10–C13. [Results and reproduction](student-experiments.md). All batches collected into .tsugimi/teacher-export-v6 with 10,819 distinct teacher-judged requests. Audit, byte replay and both tokenizer checks passed. Six Qwen3 adapters trained on 128 queries each in .tsugimi/arms-v1 and .tsugimi/paired-v1, then reloaded and scored. Their compare.json reports replayed successfully. Best student vote nDCG@10 .3063, hybrid .3137. The .tsugimi/probe-v1 and .tsugimi/probe-rotate controls show weak dependence on the actual request. No promotion or full-pool training. Verification at 41b41a3 passed 335 tests, wheel smoke and both CI jobs. Next freeze paired requests with identical candidate lists and opposing preferences before scaling training.

## Student diagnosis · 2026-12-14

M2 · C5 and C10–C13. [Diagnosis and replay](rank-diagnosis.md) with private .tsugimi/diagnose-v1/report.json. Replayed six scores and probed two GPU checkpoints. Position changes disrupted the top result more often than wrong queries. Keep serving unchanged. Test paired requests with fixed lists and order-consistency training next.

## Qwen3.5 and synopsis experiments · 2026-12-14

M2 · C5 and C10–C13. [Protocol and measured results](focus.md) at ea25847. Six adapters completed and reloaded in .tsugimi/focus-v2, including independent per-candidate scoring. Results are in results.json, with hand-authored probes under q3 and q35. The combined-loss Qwen3.5 reached .2955 nDCG@10 with short cards and .2867 with 24-word excerpts, below .3137 for hybrid. Strong explicit genre results did not transfer. No promotion. Next isolate relevant plot evidence from prompt length. Local verification passed 338 tests, model smoke, wheel checks and CI on both Python versions.

## Family recall · 2026-12-14

M2 · C5 and C10–C13. [Recall replay](focus.md#recall-alongside-ndcg--2026-12-14) in .tsugimi/recall-v1. Added early recall to student and focus scoring and deeper cutoffs to retrieval replay. Verified unchanged top-eight and top-ten coverage for every query and replayed archived student metrics. 339 tests and wheel smoke passed. No new inference or serving changes. To improve Recall@10, evaluate larger candidate sets before truncation.

## Full top-100 reranking · 2026-12-14

M2 · C5 and C10–C13. [Protocol, commands and split audit](focus.md#reranking-100-candidates). From 5f28c43, added frozen top-100 scoring and full-pool pointwise training. Pilot in .tsugimi/deep-v1 scored .1014 nDCG@10 and 9.29% Recall@10 versus .3137 and 24.98% for hybrid on 119 development queries. Owner stopped the synopsis pass. Short cards only going forward. Full 10,819-query job started with scripts/scale-point, logging to .tsugimi/scale-point-v1/train.log with automatic scoring to .tsugimi/deep-scale-v1/report.json. Check for the running process before restarting. Local semantic checks, 346 tests and wheel smoke passed. No serving changes. Next review full-scale results and reserve fresh similarity queries.

## Full-pool run completed · 2026-12-15

M2 · C5 and C10–C13. [Results](focus.md#full-pool-results--2026-12-15) at 941d24f. Both CI jobs passed. All 10,820 optimization steps completed, the adapter reloaded, and all 11,900 scores are saved in .tsugimi/deep-scale-v1. The report reproduced byte for byte. Standalone nDCG@10 .1522 and Recall@10 13.01%, blend .2967 and 24.01%, hybrid .3137 and 24.98%. Keep hybrid. Next collect deeper single-reference teacher labels and freeze fresh evaluation queries. Synopsis work remains paused.

## ListMLE experiment · 2026-12-15

M2 · C5 and C10–C13. [Method and commands](list-mle.md). Recovered both full permutations for 10,819 queries and reproduced the training export byte for byte. Active run in .tsugimi/list-mle-v1 uses eight-title groups, title and genres only. Balanced group evaluation uses the original 119 hybrid top-100 inputs. Objective smoke, 348 tests and wheel smoke passed. Serving unchanged.

## LightOn experiment setup · 2026-12-15

M2 · C5 and C10–C13. [Generative sequence protocol](list-mle.md#generating-the-ranking-with-lighton). LightOn LW 0.8B pinned in training/light_assets.py and verified locally. Both epochs passed tokenizer preflight. Constrained probability tests, 350 tests and wheel smoke passed. Use scripts/light-rank after the ListMLE run. Compare with the released weights and preserve the window-size caveat.

## Listwise results · 2026-12-15

M2 · C5 and C10–C13. [Results and rotation check](list-mle.md#measured-results--2026-12-15). Both full-pool runs completed at e6717c4 and 5330813. Both reports replayed byte for byte. Local checks passed 350 tests and wheel smoke. Both pipeline commits passed CI. Qwen ListMLE scored .1527 nDCG@10 and 13.32% Recall@10. LightOn scored .2866 and 25.07% before tuning and .2694 and 24.94% after. Tuned LightOn retained its winner under all four input rotations on 30 of 119 queries. Keep hybrid. Next test order-balanced deeper lists on fresh queries. Synopsis work remains paused.

## Pretrained comparison · 2026-12-15

M2 · C5 and C10–C13. [Model protocol](pretrained.md) and [case studies](ranker-cases.md). Verified four Jina order/instruction conditions plus two reference controls on 119 frozen inputs. Default .1041 nDCG@10 and 9.97% recall. Appending reference genres reached .1586 and 13.95%. Removing the hybrid rating adjustment reduced fixed-pool nDCG from .3137 to .2377. Training unchanged. Keep hybrid. Qwen3-Reranker-4B queued after weight verification. Local semantic checks, 354 tests and wheel smoke passed.

## Matched ranking restart · 2026-12-15

M2 · C5 and C10–C13. Owner approved the [matched plan](matched-ranking-plan.md). The previous Qwen4B run was stopped before scoring completed. Do not resume it. Use section 6 for the first implementation and independent verification assignments. All previous teacher labels and models trained on them are historical only.
