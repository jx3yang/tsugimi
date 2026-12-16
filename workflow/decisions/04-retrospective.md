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
