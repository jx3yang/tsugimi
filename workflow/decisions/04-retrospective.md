# Retrospective

## W049 · Record where the owner had to catch a preventable failure

2026-12-15 · M2 retrospective · Owner direction and proposed procedure

**Trigger.** The owner requested a record of process failures that required their intervention, especially starting costly work before verifying the model's input and output assumptions.

**Decision and tradeoff.** Preserve the original mistake, the owner's intervention, the evidence that changed the conclusion and the remaining risk. A short record of failed assumptions costs review time and helps future agents recognize when an apparently successful run proves too little.

**Reusable procedure.** At handoff, distinguish a preference change from an avoidable miss. For each miss, identify the earliest inexpensive test that would have caught it, who should run it and what should stop if it fails. Assign a reviewer to reproduce the decisive check. Record where a check is manual or still untested.

**Evidence and outcome.** The [first review](../retrospectives/01-owner-interventions.md) covers eight recurring problems and includes an [evidence checklist](../retrospectives/01-owner-interventions.md#before-the-next-costly-run). Its effectiveness on the next experiment has yet to be tested.
