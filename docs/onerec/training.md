# Training roadmap for generative retrieval and ranking

M2 · C5, C9–C13 · 2026-12-19 · Planned after `ce0da2a`. The [SID foundation](foundation.md) is complete. No neural retriever, language adapter or ordered-list generator has been fitted. The [experiment contract](experiments.md) controls split isolation, evidence, metrics and promotion. This roadmap adds pretraining, transfer and ordered supervision. Start execution in a later session.

## First swarm

| Owner | Independent deliverable | Dependency for scaling |
| --- | --- | --- |
| SID model | Small causal decoder, exact masked probabilities and toy catalog traces | Supervisor reproduces token and family probabilities |
| Dense baseline | Exhaustive two-tower scorer, frozen cosine and aligned evaluation harness | Same fit rows, inputs, eligible families and loss as SID |
| Collaborative data | Viewer holdout, sampled favorites, training-only masks and profile baselines | Recreate holdout before deriving graphs or fitting representations |
| Teacher data | Query taxonomy, split manifests, synthetic fixtures and blinded judging protocol | Review evidence, privacy and judge controls before bulk generation |
| Independent supervisor | Rebuild critical examples from source, test failures, compare manifests and sign off each stage | A failed check blocks dependent runs |

Keep training code in `training/sid/`, evaluation in `evals/retrieval/`, fixtures in `tests/` and private outputs under ignored `.tsugimi/`. Run CPU preparation in parallel. Schedule one GPU job at a time. Start with the direct supervised baseline in C. A and B are independent pretraining experiments. Compare their checkpoints against the same baseline before combining them. D and E require separate evidence gates.

## A · Catalog grounding

**Question.** Does teaching a model to locate a described anime help it recommend a different, relevant anime later?

Use fold-permitted works only. Pair the exact work SID with synopsis excerpts, aliases, genre and tag descriptions, then separately test audited paraphrases. Group variants by family before generation and balance sampling across works. Freeze the codebook and MiniLM encoder. Train the query projection and decoder in C on the sum of next-code negative log probabilities. Start with unique 32. Shared paths require a within-leaf work loss for identification.

Enable the source work for this identity task. Restore self-family exclusion in recommendation. Measure exact work accuracy, per-level accuracy, prefix survival and work Recall@10/100, with title-visible and title-hidden variants separate. Report appended works separately. Use C to test transfer and include a matched dense grounding control. Recovering a title alone cannot establish recommendation quality.

## B · Collaborative pretraining

**Question.** Can an unordered set of favorites teach useful associations beyond content?

Reproduce the [three-like replay](../profile-replay.md) with its own catalog. The archive has about 1.53 million profiles and 33.95 million positive ratings before restrictions. It has no reliable watch order. Hold out entire viewers first and reserve a separate validation cohort. Sample three distinct liked families as context, mask them from output and predict the remaining likes. Rotate subsets across epochs with recorded seeds. Weight viewers equally. Start with mean-pooled frozen content vectors and test SID inputs separately. Verify permutation invariance. Train the projection and decoder with C's uniform positive-family loss. Compare against matched dense training, popularity and all positive cosine voters on the same cohort. Recover the existing 78.64% Recall@100 control before interpreting changes.

**Transfer requires a separate fit.** For each title fold, filter all profile inputs, targets, code assignments and training denominators to that fold's allowed families before learning. Reuse its frozen codebook. Never import a checkpoint trained on the unrestricted profile catalog. Compare scratch, A only, B only and, if justified, A then B with identical downstream steps. Include a compute-matched longer scratch run. Report gains separately for single-title retrieval and preference reconstruction.

## C · Anonymous retrieval and direct ranking

Use the [stable bundles](foundation.md) for all five inner folds. The outer training set has 699 references and 3,128 unordered positive edges. The 1,000 resolved evaluation queries are for reporting after model selection. The model must be able to address all 5,911 eligible works.

* Freeze MiniLM and the quantizer. Train the 384-to-128 context projection, code and position embeddings, two four-head causal blocks with 512-wide feed-forward layers, and three level-specific output heads. For shared leaves also train the content projections. Use AdamW, learning rate 0.001, effective batch 32, at most 30 epochs and seeds 11, 23 and 47. Follow the contract's inner-fold epoch selection.
* Compute work probability as the product of three masked conditional code probabilities and, where needed, conditional leaf probability. Sum work probabilities within each family. Minimize the mean negative log probability of the supported families per query, then average across queries. Every eligible family competes. Unobserved families are unjudged. Never teach an ordering by sorting the positive IDs.
* Compare Hybrid, frozen cosine, trained dense, permuted codes, shared 16, shared 32 and unique 32. Start with exhaustive scoring. Compare beam widths 128 and 256 against exact probabilities. Separately test budgeted Hybrid plus SID and Hybrid plus dense unions at 100 distinct families.
* Primary endpoint is paired macro Recall@100 against Hybrid's 59.03%. Report nDCG@10, Recall@10, unsupported prefixes, recovered and displaced hits, coverage, latency and memory. Compare direct ranking, reranking the same ordered Hybrid 100 and reranking each retriever's own pool under the [clean ranking contract](experiments.md). Keep contaminated fitted checkpoints out.

## D · Free-form language model with SID tokens

**Question.** Can a pretrained instruction model preserve language understanding while learning to emit legal anime codes?

Select a locally feasible 0.8–4B checkpoint after architecture, license and GPU memory review. Pin model and tokenizer revisions. Start with unique 32. Add 96 level-specific tokens and two item delimiters. Verify each is atomic, distinct and round-trips. Retain the native stop token. Freeze the original vocabulary rows and base weights. Train new input and output rows, handling tied weights explicitly. Compare new rows alone, then LoRA on attention query, key, value and output projections, then additional feed-forward adapters where supported. Record exact module names, trainable counts, adapter rank and scale before fitting. Start adapter learning rate at 0.0001. Verify old rows stay unchanged after an optimizer step including weight decay.

Use masked causal cross-entropy on answer codes and delimiters. Keep prompt tokens out of the loss. Compare original text, the [principles prompt](../soft-tags.md), parser context and both while holding catalog evidence fixed. Check independent language and preference-flip controls before and after tuning. Validate generation on raw requests, including negation, ambiguous titles and unspoken genres. Use the 576 discovery training prompts as seeds for coverage analysis. They supply no relevance grades.

## E · Ordered recommendation generation

Build at least **10,000 accepted training queries**, reporting unique scenarios and paraphrases separately. Cover single and multiple references, mood, plot, character relationships, explicit constraints, mixed preferences and conversational language across the [anime taxonomy](../anime-benchmarks.md). Freeze held-out scenarios and families before generating variants. Reject duplicates and leakage. Keep evaluation requests and judge ballots out of training.

Use GPT-6.3 Astra teacher agents with permitted evidence to order pooled candidates from diverse retrievers. Blind source, scores and position. Retain evidence, uncertainty, order checks and model revisions. Never transmit private catalog text without authorization. Require independent review of a pilot before scaling. Use separate blinded judges with the [discovery rubric](../anime-evaluation.md). No human labelers are available.

Train on reviewed ordered lists, conditioning each new item on all previous items. Apply teacher-forced cross-entropy to the complete answer including boundaries and stop. Mask consumed families and enforce explicit constraints during decoding. Test actual free-running top tens against independent item scoring and a shuffled-order training control. Report useful choices in five, pooled nDCG@10 where supported, redundancy, invalid IDs, underfill and constraint failures. Keep teacher imitation separate from viewer satisfaction. Defer DPO to independently validated preference pairs and behavioral rewards to real exposure and outcome data.

## Mandatory preflight for every model

1. Log one raw input, token IDs, attention and eligibility masks, target IDs, output shapes, logits, generated IDs and resolved works. Confirm the intended next-token positions and the exact model inputs. Keep private traces local.
2. On a hand-computed catalog with a collision and two editions, verify probability mass one, exclusion masking, empty results, target-order invariance and teacher-forced versus incremental scoring under declared tolerances.
3. Overfit a tiny fixture, check finite gradients and frozen parameters, then verify a shuffled-label control loses held-out signal. Checkpoint and reload before comparing rankings.
4. Require an independent supervisor to reproduce the example, negative controls, split hashes and actual decoded outputs. Record failures before changing a prompt, split or evaluator. Run a one-batch memory and timing check before scaling.
5. Keep deployment separate. Follow the existing paired statistical gates and require new disjoint evidence, service budgets and exact demo parity before promotion.
