# Retrospective

## W049 · Record where the owner had to catch a preventable failure

2026-12-15 · M2 retrospective · Owner direction and proposed procedure

**Trigger.** The owner requested a record of process failures that required their intervention, especially starting costly work before verifying the model's input and output assumptions.

**Decision and tradeoff.** Preserve the original mistake, the owner's intervention, the evidence that changed the conclusion and the remaining risk. A short record of failed assumptions costs review time and helps future agents recognize when an apparently successful run proves too little.

**Reusable procedure.** At handoff, distinguish a preference change from an avoidable miss. For each miss, identify the earliest inexpensive test that would have caught it, who should run it and what should stop if it fails. Assign a reviewer to reproduce the decisive check. Record where a check is manual or still untested.

**Evidence and outcome.** The [first review](../retrospectives/01-owner-interventions.md) covers eight recurring problems and includes an [evidence checklist](../retrospectives/01-owner-interventions.md#before-the-next-costly-run). Its effectiveness on the next experiment has yet to be tested.

## W050 · Make the supervisor reconstruct evidence independently

2026-12-16 · Owner direction and observed practice

**Trigger.** Prior review allowed an unsupported model assumption to survive until the owner challenged it. No human labeling team is available.

**Decision and tradeoff.** Give the supervisor a falsifiable claim, raw inputs and authority to block dependent work. Require a second way to compute the result and a failure case on the integrated product. This duplicates some effort and reduces the risk of two agents trusting the same faulty helper. An independent calculation can establish correctness under a proxy. It cannot establish that the proxy measures user satisfaction.

**Reusable procedure.** Before execution, record what varies, what stays fixed, what evidence would contradict the claim and what remains unmeasured. Reconstruct a small example before scaling. Compare identifiers and intermediate outputs as well as summary numbers. Check error handling through the user interface. If reconstruction fails, keep the disagreement visible and pause dependent changes.

**Evidence.** The reviewer reconstructed [candidate pools](../../docs/expansion.md) from the source matrix, recomputed baseline predictions from weights and checked real CLI and API outputs. The [synthetic stress check](../../docs/intent-evaluation.md) exposed errors hidden by perfect clean-input results. Reproduction remains a manual review step.

## W051 · Verify a replacement data source before attributing gains to an algorithm

2026-12-16 · Owner priority and observed practice

**Trigger.** The owner asked to improve the evidence base first and then explore other methods. The candidate replacement had a familiar schema and a newer publication date.

**Decision and tradeoff.** Check example identities, duplicate semantics, value ranges, timing and permissions before scaling. Hold the original calculation fixed while swapping the source. Then hold the new source fixed and compare methods at the same budget. This adds a baseline run but separates changes in data coverage from algorithm changes. It still cannot isolate every difference between populations.

**Evidence.** A [source audit](../../docs/feedback-sources.md#ratings-refresh-audit--2026-12-16) found incompatible identifier namespaces, undocumented zero values and missing event times. The [experiment protocol](../../docs/retrieval-methods.md) recorded the controls before scoring. The previous baseline outputs reproduced on all 119 inputs.

## W052 · Separate changes in membership from changes in order

2026-12-16 · Observed practice

**Trigger.** Adding options changed the scores of options already present.

**Decision and tradeoff.** Preserve a separate baseline on the original input. Score the expanded input in full, then remove the additions without rescoring and compare the remaining order with the baseline. Show both complete runs in comparison tools. The extra pass reveals how much changed among shared options. It cannot establish which part of the scoring system caused the change.

**Evidence.** The [controlled replay](../../docs/union-replay.md#where-the-gains-went) found that most of the measured recall improvement came from reordering existing options.

## W053 · Verify the actual execution path after switching environments

2026-12-16 · Observed practice

**Trigger.** A resumed job could see its dependencies but lost access to the accelerator. After access returned, arithmetic on different devices produced different scores.

**Decision and tradeoff.** Test a real operation in the target runtime, then replay one representative end-to-end example using the intended precision, device and batch shape. Preserve the original tolerance. Independently reproduce the result before scaling. Store input and output digests for resumable work. This costs a short validation run each time the environment changes.

**Evidence.** The [precision audit](../../docs/semantic-tuning.md#cuda-preflight-and-reproduction) caught two deviations that a successful library import or unchanged winning result would have missed.

Follow-up. A short probe passed, yet full replay found a precision failure from batching formerly separate calls together. The reviewer reproduced it with the same input states. Preserve per-example gates during large runs and make intermediate artifacts reusable across downstream fixes. See the [incident](../../docs/semantic-tuning.md#precision-correction-during-extraction).

## W054 · Reproduce public examples whenever behavior changes

2026-12-16 · Owner direction

**Trigger.** The owner requested that recorded examples always match the latest selected behavior.

**Decision and tradeoff.** Capture the real product, verify each displayed result against a separately executed command and an independent replay, and bind the public example to the source and artifact versions. Rebuild after behavior changes. Public CI checks drift while a provisioned checkout verifies private dependencies. This adds release work and prevents stale examples from representing a changed product.

**Evidence.** The [demo procedure](../../docs/demo.md) verified two full result lists and the page rendering. Negative tests reject changed queries, order, titles and identifiers.

## W055 · Audit the sample left after exclusions

2026-12-16 · Owner direction and observed practice

**Trigger.** Removing previously seen examples left a population outside the intended product scope.

**Decision and tradeoff.** Compare the final sample with the intended audience and task before adding results to a headline metric. Keep useful out-of-scope runs as separate stress tests and link them from the backlog. Report gaps in coverage even if the benchmark stays small.

**Evidence.** The [scope review](../../docs/backlog.md) preserved the earlier experiment and separated it from the new evaluation.

## W056 · Audit relationships beyond split identifiers

2026-12-16 · Observed practice

**Trigger.** Independent review found related examples on both sides of a split even though their group IDs were disjoint.

**Decision and tradeoff.** Keep the evaluation sample fixed, check an independent relationship source in both directions and quarantine directly linked groups from training. This costs training coverage and may exclude loosely related records.

**Reusable procedure.** Before fitting, expand held groups to all their members, inspect cross-split links, record the exclusion policy and verify the entire training input after filtering. Include unlabelled context, report attrition and state which relationships remain unchecked.

**Evidence and outcome.** The [benchmark audit](../../docs/anime-benchmarks.md) found 32 links. A second implementation reproduced the revised exclusions and verified all training positions. More distant or undocumented relationships remain possible.

## W057 · Test requests without the organizing vocabulary

2026-12-16 · Owner direction and observed practice

**Trigger.** A generated suite covered every internal category but always supplied a category or concrete topic.

**Decision and tradeoff.** Preserve the original benchmark and add a separately scored slice where users describe needs in their own terms. Direct and indirect expressions of a need share one split. This adds coverage while limiting the number of independent cases.

**Reusable procedure.** Audit the clues embedded in generated inputs. Remove internal labels from model inputs. Replay short and contextual requests through the actual entry path, inspect intermediate interpretations and verify that inferred hints remain optional.

**Evidence and outcome.** The [implicit request replay](../../docs/anime-benchmarks.md#when-the-viewer-only-describes-a-feeling) exposed a routing error and a misleading keyword match. Both remain open.

## W058 · Verify what “off” actually disables

2026-12-16 · Owner direction and observed practice

**Trigger.** The owner asked for comparisons with and without a capability. The previous baseline already included part of that capability.

**Decision and tradeoff.** Keep the incumbent as a regression control and construct an explicit bypass. Add intermediate variants to separate interpretation, optional augmentation and eligibility changes. More variants cost extra runs but expose the contribution of each change.

**Reusable procedure.** Trace one request to confirm which inputs reach each branch. Verify equal downstream budgets. Test that the branches agree where no transformation is requested. Audit changed outputs for missing evidence before treating increased agreement as improvement.

**Evidence and outcome.** The [paired study](../../docs/understanding-benchmark.md) showed that structured filters explained the constraint gains. Several apparently consistent results relied on fallback data.

## W059 · Test the added value over what ships today

2026-12-16 · Owner direction and observed practice · Revises W058

**Trigger.** The bypass in W058 removed useful capabilities the existing application already had. It answered a different question from the decision to add a new component.

**Decision and tradeoff.** The owner requested the strongest current end-to-end path as the default control. Disable only the proposed change. Compare the final user-visible output under the same downstream configuration, retaining upstream errors. Keep stripped-down controls for diagnosis. The full comparison costs more and can expose interactions that intermediate metrics miss.

**Reusable procedure.** Identify the deployment decision, snapshot current behavior, state exactly what changes and replay paired inputs through the final stage. Verify actual output parity with the application on normal and difficult inputs. Only skip identical computations when all effective inputs and deterministic processing match. Distinguish changes in output from measured benefits.

**Evidence and outcome.** The [incremental replay](../../docs/incremental-understanding.md) found the proposed layer preserved straightforward title plans. The earlier bypass credited the proposal with capabilities that already existed.

## W060 · Separate principle design from evaluation examples

2026-12-17 · Owner suggestion and observed practice · Extends W059

**Trigger.** A rule written after seeing a failure can appear to generalize when measured on the same examples.

**Decision and tradeoff.** Ask an agent in a fresh context to derive general decision criteria from the task contract. Have an independent reviewer design contrasting checks. Record what each could see. A fresh context reduces exposure to project examples and cannot guarantee an unseen test set.

**Reusable procedure.** Freeze the policy, vary its delivery separately from other context, verify the generated outputs, then measure the effect on the final product. Retain failed controls and keep development probes separate from held-out evidence.

**Evidence and outcome.** The [soft preference pilot](../../docs/soft-tags.md) showed that plausible intermediate answers could still move valued results down the list.
