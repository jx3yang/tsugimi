# Conception and design

Retrospective entries recorded 2026-12-14 from the owner’s planning instructions and repository artifacts. Dates below are recording dates. The sequence groups related decisions. Application implementation has not started.

## W001 · Design before implementation

2026-12-14 · Owner direction

The owner requested a greenfield rebuild and reserved implementation until review and agreement. The agent should identify outcomes, assumptions, alternatives, dependencies, acceptance checks and open questions first. Present the smallest useful design for review. This spends time up front to avoid committing code to a misunderstood objective. The [plan](../../PLAN.md) remains a draft. Feedback on one choice does not approve the whole plan.

## W002 · Keep reference material separate

2026-12-14 · Owner direction

The owner wanted the original preserved while giving the rebuild freedom to diverge. Keep a separate reference checkout, record the revision and perform experiments in isolated copies or temporary storage. This requires extra setup and makes comparisons reproducible. The [inventory](../../docs/baseline.md) records the revision. The reference checkout was checked for changes after inspection.

## W003 · Revise provisional plans against evidence

2026-12-14 · Observed practice

An earlier session lacked source access and produced a provisional scaffold. Once access became available, the agent compared stated goals with actual entry points and effects, then checked one uncertain behavior in isolation. The advertised product extended beyond the implemented workflow. Classify each finding as observed, inferred or unknown before updating the plan. This adds investigation time and avoids turning guesses into requirements. See the [baseline and probe](../../docs/baseline.md). Full runtime behavior remains unverified.

## W004 · Design the whole user journey afresh

2026-12-14 · Owner direction

The owner explicitly challenged adherence to the inherited design and asked for end-to-end tradeoffs. Start with user outcomes and failure cases. Compare alternative systems under the same constraints, record downsides and state what evidence would reverse the recommendation. Separate explicit constraints from inherited preferences. The [architecture review](../../docs/architecture.md) documents alternatives. The extra design work has not yet been validated by implementation.

## W005 · Establish a directory map and a session entry point early

2026-12-14 · Owner direction

The owner wants agents to resume without conversation history. Give the repository a short entry file, a plan, linked domain documents, component contracts and clear homes for verification and deployment. Document proposed paths before filling them. Create implementation folders when needed. This reduces rediscovery but requires link and status maintenance. [AGENTS.md](../../AGENTS.md) and the [directory map](../../PLAN.md) exist. A fresh-session comprehension check is still pending.

## W006 · Separate reusable procedures from product logic

2026-12-14 · Owner direction

The owner wants reusable components, skills and deterministic verification. Identify inputs, outputs, invariants and failure cases before extracting a procedure. Let agents interpret intent and propose changes. Give repeatable checks to scripts shared with CI. Generalizing too early adds maintenance work. The [procedure list](../../AGENTS.md) captures candidate workflows. No reusable skill or automation has been validated yet.

## W007 · Treat corrections as changes to scope

2026-12-14 · Observed practice

The agent initially extended a reuse request to several technical choices. The owner clarified that only one category was fixed. On correction, identify exactly what changed, preserve unaffected decisions, update dependent contracts and search for stale assumptions. This costs more than editing the summary alone. The [plan](../../PLAN.md) now distinguishes selected inputs from open choices. Future reviews should check that recommendations have not silently become requirements.

## W008 · Use an editable diagram for architecture review

2026-12-14 · Observed practice

The owner requested a visual explanation. The agent created an [editable diagram](../../docs/recommendations.svg), rendered a [preview](../../docs/recommendations.png) and linked both from the plans. An editable source and accessible preview need to stay synchronized. Verify rendering independently. Opening the user's browser failed in this environment, so distinguish an available artifact from a confirmed desktop action.

## W009 · Define how to judge alternatives before tuning

2026-12-14 · Owner direction

The owner asked how methods would be tested and how the evaluation examples would be obtained. Define representative tasks, evidence sources, labeling rules, a baseline, comparison budgets and acceptance criteria. Separate development feedback from final evaluation. Independent review costs time, so use a pilot to estimate effort. The [evaluation protocol](../../docs/golden-dataset.md) exists. No data has been collected and no result has been established.

## W010 · Bound parallel work with shared contracts

2026-12-14 · Proposed

The owner requested support for independent agents. The proposed mechanism is to freeze shared examples, define owned paths, appoint an integration owner, isolate working copies and verify the combined change. This limits conflicts but incurs coordination overhead. Use only when parallel work is requested and independent tasks exist. [Agent guidance](../../AGENTS.md) describes the approach. No parallel implementation has been tried.

## W011 · Verify a thin end-to-end path before expanding

2026-12-14 · Proposed

A large design can hide integration mistakes. After approval, take one successful user journey and one failure through all essential boundaries with controlled fixtures. Verify observable results and recovery from a clean setup before expanding. This defers real-world scale testing, which must follow separately. The [first milestone](../../PLAN.md) describes the proposed trial. No implementation or verification result exists yet.

## W012 · Maintain a cross-project workflow history

2026-12-14 · Owner direction

The owner requested a separate record of every workflow decision through product finalization for later skill creation. Record decisions, rationale, evidence and reversals as they occur. Keep technology-specific choices in product documents. The ongoing maintenance cost is a short review at each handoff. This [workflow index](../README.md) and the [agent instructions](../../AGENTS.md) establish the practice. Future sessions will supply evidence of whether it works.
