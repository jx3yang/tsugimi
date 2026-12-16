# Where the owner had to intervene

2026-12-15 · M1–M2 · Review of work through [4a8918b](https://github.com/jx3yang/tsugimi/tree/4a8918b)

The owner had to act as the first person checking several basic assumptions. We ran experiments before establishing what the model output meant, what evidence each participant saw and what the evaluation could measure. More agents then repeated those assumptions. We also waited for prompting on independent work the owner had already authorized. We needed more initiative on execution and earlier scrutiny of the claims behind it.

This record separates the owner's questions and corrections from what subsequent tests established. A failed method can still teach us something. The process failure was letting an unverified method support a conclusion or drive more work.

## 1. We fitted a model before proving that its output represented the decision

**Owner intervention.** The owner asked to see Qwen's literal input, full output and parsing code, then questioned whether the logits were intended as ranking scores at all. The owner also requested a review of the Jina paper and implementation and a rerun of the released checkpoint before tuning.

**What we missed.** We could extract four letter logits and compute a loss. That proved the arithmetic worked. It left open whether the model intended to answer with a letter, whether each letter mapped to the right item and whether the ranking responded to the request.

**What the checks found.** In one real Qwen probe the four letters together had **0.128%** probability. The most likely continuation was “Based”. Free generation included the reference and omitted a candidate. In a separate direct-generation probe, 18 of 20 outputs were complete permutations, yet all 12 catalog presentations returned A,B,C,D. Rotating the titles changed the winning title every time. Even a high parse rate would have missed the failure. We [rejected these readouts](../../docs/matched-pilot.md#decoder-acceptance). That finding applies to the tested interfaces, not every use of Qwen.

**What should have happened first.** Trace a real example through the release implementation. Capture the unrestricted output before parsing, the decoded result and its mapping back to IDs. Ask for a different answer while keeping the choices fixed. Then move the correct choice without changing the request. Reject malformed answers instead of filling gaps. Compare an optimized implementation with the native one. A failed control stops scale-up for that method.

**What changed.** The [architecture audit](../../docs/ranker-architecture.md) distinguishes generated text from Jina's projected marker embeddings and cosine scores. A [full-context replay](../../docs/ranking-heads.md#full-context-input-repair) checked input preservation and exposed order sensitivity. The current fit trains fusion weights and keeps Jina frozen. Native parity verifies the implementation. Relevance and order robustness still require separate evidence.

## 2. We compared methods that received different evidence

**Owner intervention.** The owner asked why hybrid had better information and whether the same fields had also been withheld from the teacher.

**Failure and consequence.** Identical candidate IDs hid a major difference. Hybrid could use the resolved reference, catalog metadata, ratings and description vectors. Early rerankers received a query and restricted title and genre cards. The teacher also saw restricted evidence. The observed gap could reflect the information supplied, the scoring method or both. Even perfectly learned teacher preferences would inherit the information limit.

**Correction.** Freeze a canonical example for every competitor and labeler. Compare actual rendered inputs after tokenization, truncation and missing-value handling. A [length probe](../../docs/ranker-architecture.md#jina-reranker-v35) found eight proposed queries exceeded the wrapper's query cap even though the full contexts fit. Keep teacher labels tied to the evidence version. Regrade after material changes. The [retirement record](../../docs/retired-experiments.md) excludes incompatible labels. The current hybrid versus Jina-MLP benchmark compares complete pipelines on a common pool. It cannot isolate the effect of Jina alone.

## 3. We described the labels without explaining what the student learned

**Owner intervention.** The owner had to ask which students were language models, whether training used pairs or sequences, and which layers, loss and objective would be used. The requested experiment was listwise.

**Failure and consequence.** A teacher ordered a list, but an [early student loss](../../training/student.py) consumed pair indices. Another experiment independently scored individual candidates. Neither establishes the effect of training a model on a joint list objective. A model can also use a listwise loss without seeing the other candidates during its forward pass.

**Correction.** Show one example from raw judgment through target construction, forward pass, scalar loss and inference. Name the trainable parameters, frozen layers and hypothesis. Check gradients, fit a tiny controlled example and verify predictions after reload. Keep [historical objectives](../../docs/list-mle.md) separate from the [current fusion fit](../../docs/ranking-heads.md#fit-contract). The latter learns a distribution over each list using community evidence. It is not a fine-tuned Jina checkpoint.

## 4. We let dataset size stand in for actual training coverage

**Owner intervention.** The owner asked for at least 10,000 queries, then asked how many actually reached training, how the splits worked and whether community evidence was substantial enough to interpret a regression.

**Failure and consequence.** Early comparisons used 128 requests per run. The [later 10,819-request run](../../docs/focus.md#full-pool-results--2026-12-15) contained just 898 single-reference requests. The separate current pipeline starts with 6,400 single-reference training intents and retains 695 unique supported seed families. These counts describe different runs. Presentations, votes and permutations do not create independent requests. A small pilot can check mechanics but cannot justify a broad model verdict.

**Correction.** Report counts from source rows through joins, exclusions, unique intents, families, split assignment, usable labels and examples actually seen by the optimizer. Break them down by intended query type. Report overlap and missing judgments. The [source audit](../../docs/feedback-sources.md) and [current fit](../../docs/ranking-heads.md#fit-contract) now document important losses. The current model still has fewer than 10,000 training lists. Human evaluation and coverage of less popular items remain open. A drop in a metric alone does not establish bad community data or inadequate training volume.

## 5. We chose a metric the experiment could not change

**Owner intervention.** The owner requested recall alongside nDCG, then specified retrieval of 100 candidates followed by reranking all 100.

**Failure and consequence.** In the [eight-slot pilot](../../docs/focus.md#recall-alongside-ndcg--2026-12-14), positions nine and ten stayed fixed. Reordering the first eight could change nDCG@10 but could never add a relevant item to the top ten. Flat Recall@10 supplied no evidence about the reranker's ability to recover missed items.

**Correction.** Before a run, construct a case where a relevant item moves from rank 11 to rank 10. Verify that the intervention can make that move and the metric responds. The [current replay](../../README.md#benchmark) allows all 100 items to move. Recall@100 is deliberately constant and measures the shared retrieval ceiling. Report it separately from ordering quality.

## 6. We scaled work before isolating the reason for an outcome

**Owner intervention.** The owner repeatedly asked for actual case studies, inputs and outputs, then asked us to separate metadata from semantic scoring and compare synopsis-based methods independently.

**Failure and consequence.** We offered explanations for ranking changes before showing where the relevant item was lost. Some comparisons changed the training mix, evidence and scoring method together. A result table could not distinguish a missing candidate from a weak reranker or a broken decoder.

**Correction.** For both a win and a loss, show the parsed request, candidate inclusion, input evidence, component scores, final position and available judgment. Change one factor on a frozen pool and include a negative control. [Independent head comparisons](../../docs/ranking-heads.md#jina-synopsis-swap-and-decision) now separate the effect of synopsis evidence from learned fusion. Selected examples explain mechanisms. They do not estimate average quality.

## 7. The owner became the end-to-end tester

**Owner intervention.** The owner identified self-recommendations and supplied everyday queries that failed, including shortened names, a translated title, a one-word reference, a mood and two titles joined by “or”.

**Failure and consequence.** Component tests and frozen lists began too far downstream. They assumed a resolved reference. A shared error message concealed several causes. *My Dress-Up Darling* was missing from the candidate catalog, *Takopi* matched a series and a film, and the parser already recognized both *Attack on Titan* and *Death Note* before the runner rejected them.

**Correction.** Run representative requests through the exact public command, starting with raw text. Assert resolved identities, ambiguity handling, exclusions, constraints and the candidate IDs reaching both methods. Add a failing regression for each new class of failure. The [CLI tests](../../tests/test_experiment.py) and [lookup, discovery and multi-title notes](../../docs/ranking-heads.md#reference-lookup) cover the repairs. The 119 single-title queries still cannot establish mood or multi-title relevance.

## 8. The owner had to manage execution and verification

| What the owner had to prompt | What went wrong | What to do next time |
| --- | --- | --- |
| Start acquisition, scale past the pilot and continue independent work | A small successful download was treated as a stopping point. The owner repeatedly had to restart ready work. | Give each dependency an owner and a completion condition. Report acquired, usable and missing counts. Continue authorized work with source limits, pacing and retries. See [W023–W025](../decisions/03-parallel-work.md#w023--assign-an-owner-to-the-upstream-dependency). |
| Explain CPU use and background activity | A restricted runtime gave incomplete information about hardware. Job state and purpose were unclear to the owner. | Check device visibility in the actual execution environment. Record each job's purpose, progress, last verified output and stop condition. See [W030](../decisions/03-parallel-work.md#w030--check-hardware-in-the-intended-execution-environment). |
| Explain findings and assign an independent supervisor | Progress reports described activity while the owner still lacked the case-study conclusions. Parallel workers could reproduce the same mistaken assumption. | Agree on one acceptance example before delegation. Have a reviewer independently reproduce it and try to disprove the key assumption. Report the finding, evidence, implication and remaining uncertainty. See [W040–W041](../decisions/03-parallel-work.md#w040--restart-from-a-written-plan-and-independently-inspect-each-contribution). |
| Version training, remove misleading results and correct Git attribution | The owner had to specify reproducibility and cleanup expectations. Published commits used the tool identity. | Keep runnable procedures and failure evidence, retire invalid comparisons, check author and committer before publishing, and verify remote attribution. [W047–W048](../decisions/03-parallel-work.md#w047--retire-misleading-results-without-losing-reproducibility) record the changes. |

## Before the next costly run

The lead should supply the following evidence without waiting for the owner to ask. The reviewer should record **pass**, **fail** or **unverified** for each applicable check, with an artifact or command. Continue unrelated work while a failed assumption is investigated.

- [ ] State the claim, baseline, variable being changed and a result that would disprove the claim.
- [ ] Trace one normal input and one difficult input through the real implementation, including unrestricted output and conversion to the final decision.
- [ ] Demonstrate target sensitivity, presentation stability, invalid-output handling and native parity where applicable.
- [ ] Compare the evidence received by every participant, including the teacher. Record any intentional differences and limit the claim accordingly.
- [ ] Show the actual training population, split overlap, supervision, objective, trainable parameters and reload check.
- [ ] Prove the metric can detect a known improvement and a known regression. Exercise the user's entry point.
- [ ] Have a separate reviewer replay the critical example and report unresolved failures before increasing scale.

These are review instructions. They are not an automated enforcement mechanism. The earlier decisions [W037–W044](../decisions/03-parallel-work.md#w037--check-that-the-intervention-can-change-the-metric) remain the detailed record.
