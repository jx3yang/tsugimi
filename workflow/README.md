# How we build products with AI

This is the project’s working history of collaboration between the owner and AI agents, from the initial brief through release and follow-up. Its purpose is to preserve enough context to turn proven practices into reusable skills later.

**Scope test.** Would the decision still help a team building a different product? Record how the team framed a problem, divided work, reviewed evidence, handled feedback or verified completion. Keep choices of models, providers, algorithms, schemas and domain metrics in the [engineering plan](../PLAN.md) and its supporting documents. For example, record why we agreed to define a benchmark before tuning. Leave the scoring formula in the benchmark spec.

## What the owner had to catch

Read the [M1–M2 retrospective](retrospectives/01-owner-interventions.md) for failures, owner interventions and remaining risks. Use its [pre-run checklist](retrospectives/01-owner-interventions.md#before-the-next-costly-run) before scaling an experiment.

## Decision history

| Phase | Record | Current evidence |
|---|---|---|
| Conception and design | [W001–W012](decisions/01-conception-and-design.md) | Initial design recorded. Owner directions, observed practices and proposals are distinguished below. |
| Implementation | [W013–W015, W019–W020, W022](decisions/02-implementation.md) | First runnable path, mutation test and environment diagnosis and metered experiments |
| Parallel implementation | [W016–W018, W021, W023–W048](decisions/03-parallel-work.md) | Three isolated workstreams, combined verification and reporting |
| Retrospective | [W049–W060](decisions/04-retrospective.md) | Owner interventions and independent reproduction when expert review is unavailable |

Add a phase file when work actually enters a new phase. Continue through implementation, integration, evaluation, deployment, final acceptance and retrospective. Capture reversals, rejected approaches and unsuccessful trials. Do not prefill outcomes.

## Recording procedure

1. When a workflow decision is made, add a dated entry in the same change using the [template](TEMPLATE.md). Use the next W number across all phase files. For parallel changes the integrator resolves overlapping IDs and links.
2. State the trigger, who chose what, the tradeoff and how to repeat it. Link evidence or write a short standalone summary of an owner instruction. Avoid transcripts, secrets, personal details and machine-specific setup.
3. Use **Owner direction** for explicit user decisions, **Observed practice** for something actually tried and **Proposed** for untried approaches. An owner direction does not imply successful execution. For a change of direction append a dated entry linking the earlier ID and mark the earlier entry superseded. Keep its rationale.
4. Append dated outcomes or failures to the relevant entry as evidence arrives. Update this index and active instructions if needed. Routine executions belong in task handoffs unless they teach a new workflow lesson.
5. At handoff check for missing choices, stale directions and unsupported success claims. For a new session, read this index and the relevant phase entries only.

## Turning records into skills later

At each milestone, group entries that solve the same recurring problem. Find a concrete input, expected artifact, failure example and independent check. Extract project names and technologies into parameters. Identify which steps require judgment and which belong in deterministic scripts. Try the procedure on an unrelated project or neutral fixture before recommending it as reusable. Preserve skips, time costs and failures alongside successes.

Example candidate from W002 and W003: given a project brief and an existing repository, produce a revision-pinned inventory separating intended outcomes, implemented behavior, observed evidence and unknowns. Test it on a small unrelated utility whose README promises a missing feature. A passing run flags the gap without touching the utility. This candidate has not been tested across projects.

This directory contains decision records. Creating or installing executable skills is a separate task.
