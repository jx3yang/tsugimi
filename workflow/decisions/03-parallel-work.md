# Parallel implementation

## W016 · Freeze a small interface and checkpoint before splitting work

2026-12-14 · Observed practice

The owner authorized parallel implementation. The lead checkpointed the working prototype and committed a shared input record and method signature before creating three branches and worktrees. Each agent owned its modules, tests and documentation. The lead owned the CLI, integration tests, shared guidance and final merges. This exercised W010. Separating paths avoided merge conflicts but left behavioral assumptions to verify. The [interface](../../src/tsugimi/contracts.py) and Git commits 1444f6b and 08fa0cd capture the starting point.

## W017 · Exchange integration examples before the branches finish

2026-12-14 · Observed practice

Ask each agent for its interface early. Write a consumer and a failing integration test while the producer is being built. Negotiate missing error types directly with their owner. Here the CLI needed to distinguish resumable work from invalid input without reading an error string. The [integration tests](../../tests/test_comparison.py) checked that distinction and a second boundary where a new data release must invalidate old review results. Intermediate integration commits depended on unmerged work. Use the merged, verified tip for handoff.

## W018 · Track progress by evidence and time

2026-12-14 · Owner direction for this swarm

The owner requested task updates every 15 minutes. For a time-boxed reporting request, track elapsed time, report each workstream's last verified artifact and blockers, and finish with a combined result. Keep isolated test counts distinct from the integrated suite because individual suites overlap. This swarm finished before the first 15-minute deadline. No recurring post-completion notifications were requested.

## W021 · Migrate worktrees and verify the local release before publishing

2026-12-14 · Owner direction and observed practice

The owner chose public visibility and asked to complete local migration first. Check each branch for unmerged work and each checkout for pending edits. Preserve ignored data, checkpoint metadata, move the linked checkouts and main tree, then repair links and rebuild path-dependent tooling. Advance already merged branches by fast-forward only. Verify every checkout, run the combined checks and confirm that the selected remote is accessible before publishing. A connected account in another session may be unavailable locally. Track publication separately from local completion.

## W023 · Assign an owner to the upstream dependency

2026-12-14 · Owner direction and observed practice

The owner prioritized data acquisition before further downstream tuning. Give an agent the smallest real external integration with a verifiable response. Agree on its interface early. In parallel, the integrator exercises the consuming application using a separately authorized input. Report live connectivity, available inputs and actually usable records separately. Here a working lookup and a sizable download still left important field gaps. See [pilot limits](../../docs/anilist.md#offline-anime-pilot).

## W024 · Continue independent work through integration

2026-12-14 · Owner direction and observed practice

The owner asked the lead to start ready tasks without waiting for individual prompts. Assign disjoint worktrees and a single integration owner. While contributors verify their changes, the lead can resolve publication and shared checks within the agreed scope. Merge completed branches, run a combined acceptance case and check hosted results at the published revision. Continue to surface decisions that require new authority.

A warm local cache hid a missing installation step on both hosted interpreters. Make dependency preparation explicit and verify the installed artifact in isolation. Preserve the [failed run diagnosis and outcome](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/status.md#public-code-and-local-research--2026-12-14) for the next release.

## W025 · Give scale-up an owner and a measurable stopping point

2026-12-14 · Owner direction and observed practice

The owner challenged the pause after a small pilot and requested parallel acquisition with pacing. Once the pilot works, keep a named contributor on the upstream dependency. Assign independent sources and shared automation to separate worktrees. Have the integrator reconcile overlaps, measure usable coverage after validation and report the remaining gap. Prefer a verified bulk artifact when available. For permitted incremental access, exercise throttling, interrupted writes and a second run that skips completed work. Separate request pacing from permission to perform an operation. See the [integrated results](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/status.md#bulk-metadata--2026-12-14).

## W026 · Keep the input fixed when acceptance criteria change

2026-12-14 · Owner direction and observed practice

A live example motivated a regression test. Independent contributors froze inputs and expectations while the integrator built the behavior. The owner revised a proposed exclusion into a bounded preference. Preserve the fixture, change the assertion, demonstrate the failing case and rerun the same suite. Add an independent example for assumptions shared between the implementation and evaluator. In this case an inspection found an incorrect grouping that a self-consistency check could never detect. See [verification notes](../../docs/benchmark-generation.md#run-the-structural-checks).

## W027 · Evaluate an optional stage independently before enabling it

2026-12-14 · Observed practice

Parallel contributors built local artifacts while the integrator tested their interfaces on small fixtures. Keep an unchanged baseline, capture each optional stage separately and check the combined path on real inputs. A coverage test can pass while the ordering gets worse. Record failures and label cases used during debugging as development evidence. Separate operational readiness, measured effect and the decision to change defaults. See [comparison results](../../docs/semantic-evaluation.md#local-results).

## W028 · Separate evidence collection from adjudication

2026-12-14 · Owner direction and observed practice

The owner asked for independent external research alongside implementation. Assign separate owners to source verification, aggregation and model judgments. Keep the judge blind to the other inputs, compare outputs only after capture, and include both likely positives and controls. Test whether a judge discriminates between them before scaling. Record failed probes and preserve unknowns. Human acceptance remains separate. See [pilot evidence](../../docs/feedback-sources.md#building-a-human-benchmark).

## W029 · Freeze evaluation groups across parallel tasks

2026-12-14 · Observed practice

Before fitting, identify related examples across all roles in the data. Block held groups wherever a training comparison can touch them. Keep an unchanged baseline, fingerprint the exact examples, and compare independent replays. When an exploratory subgroup reveals a failure, state a fallback rule before measuring it on different groups. Record both outcomes even when the second result weakens the original claim. See [the two comparisons](../../docs/learned-ranking.md#matched-comparisons).

## W030 · Check hardware in the intended execution environment

2026-12-14 · Observed practice after owner feedback

A restricted process reported the accelerator was inaccessible. An authorized host check identified an available device. Before choosing a slower execution path, distinguish environment restrictions from machine capabilities. Verify the actual backend in a real run and capture evidence in its report. Make fallback visible so it cannot contaminate timing comparisons. See [listwise execution](../../docs/listwise.md).

## W031 · Separate agent judgments from deterministic processing

2026-12-14 · Owner direction and observed practice

Use a named Codex model in independent fresh contexts for bounded judgment tasks. Give each worker a separate sanitized input and output. Reverse presentation order and keep both workers blind to prior answers. Validate completeness and consistency in code before using outputs. Preserve abstentions and report how much evidence survived. Agreement between agents sharing a model does not establish human agreement. See [the pilot](../../docs/distillation.md).

## W032 · Version the complete training procedure

2026-12-14 · Owner direction and observed practice

The owner requires training pipelines and their documentation in source control. Version preparation, dependency pins, training configuration, checkpoint verification, replay, evaluation and failure handling together. Keep bulky or restricted artifacts private and identify them by digest. Reopen the checkpoint in a fresh process and compare on unchanged examples. See the [training runbook](../../docs/llm-student.md).

## W033 · Test shortcuts with a controlled change

2026-12-14 · Observed practice

When a learned system performs unexpectedly, preserve the labeled relationships and change one incidental property of the training examples. Retrain with the same settings and check whether behavior follows that property on unchanged evaluation inputs. Record both the original outcome and the counterfactual before proposing a fix. See the [position diagnostic](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/teacher-audit.md#position-diagnostic).

## W034 · Count distinct inputs before expanding examples

2026-12-14 · Owner direction and observed practice

Define the unit of coverage before scaling a dataset. Count distinct user intents separately from labels, permutations and repeated presentations. Reserve evaluation inputs first. Audit the exported records independently for overlap, dominant examples and presentation bias. Record corrections and rerun the audit before training. See the [training pool](../../docs/training-pool.md).

## W035 · Separate recipe comparisons from controlled comparisons

2026-12-14 · Observed practice

Matching sample counts alone can leave several variables changing together. Preserve a broad comparison of realistic workflows, then build a second comparison that holds the inputs, presentation and budget fixed. Record which examples were eligible for both treatments and which were lost. Test that the intended variable is the only one that changes. See the [student experiments](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/student-experiments.md).

## W036 · Pair an explicit check with a realistic task

2026-12-14 · Observed practice

When a model improves on a narrow, mechanically verifiable test, check the intended behavior separately using realistic requests with the same choices. Keep examples authored after seeing the choices separate from preregistered tests. Report where the result transfers and where it fails. Preserve old checkpoints and isolate incompatible dependencies so the original comparison remains runnable. See the [model comparison](../../docs/focus.md).

## W037 · Check that the intervention can change the metric

2026-12-14 · Owner direction and observed practice

Before drawing a conclusion from a flat metric, identify what the experiment allows to change. Construct a small example that changes the outcome through that path. When broadening the experiment, repeat the overlap audit on the expanded inputs. Report the number of distinct examples used by the checkpoint alongside the number available and the number of repeated presentations. See the [expanded evaluation](../../docs/focus.md#reranking-100-candidates).

## W038 · Verify what the training objective consumes

2026-12-15 · Observed practice

Describe the original labels, model input, loss and inference output separately in every experiment handoff. A label can be converted into a different training signal. Preserve raw judgments and their display order so later experiments can change the objective while keeping the examples fixed. Verify that recovery reproduces the earlier export before fitting a new model. See the [listwise experiment](../../docs/list-mle.md).

## W039 · Freeze evidence before comparing alternatives

2026-12-15 · Owner direction

Give every participant, including any agent creating supervision, the same versioned evidence for a comparison. Check what arrives after rendering, normalization and truncation. Keep a separate record of each participant's decision process, objective and allowed changes. If an alternative needs a different context or evidence budget, report it in its own comparison. See the [matched evaluation proposal](../../docs/matched-ranking-plan.md).

## W040 · Restart from a written plan and independently inspect each contribution

2026-12-15 · Owner direction

Commit the approved design before parallel implementation. Give workers fresh contexts, isolated paths and explicit interfaces. Appoint a separate reviewer who tests the integrated result and each worker's contribution, including the integrator. Require concrete findings, corrections and retests. Preserve the verdict in the handoff. See the [first assignments](../../docs/matched-ranking-plan.md#6-first-parallel-implementation-and-review).

First outcome recorded in the [independent review](../../docs/matched-verification.md#independent-review). The reviewer found two defects in the integrator's work. Both fixes were retested before handoff. A successful synthetic capacity test still required a separate check against actual inputs.

## W041 · Require an independent check at each expensive handoff

2026-12-15 · Owner direction and observed practice

Separate the people or agents generating evidence from the reviewer who checks the inputs, outputs and corrections. Give reviewers the original evidence, frozen identities and explicit failure cases. Before promoting a batch, replay it and check the large release separately from the small trial. Quarantine superseded output even if the job completed successfully. A trial establishes execution feasibility. Report its scope separately from any quality claim. See the [pilot and scope limits](../../docs/matched-pilot.md).

## W042 · Check what the output means before scaling

2026-12-15 · Observed practice

Before a costly comparison, inspect the unrestricted response and verify the exact conversion to a decision. Use controlled examples where changing only the requested target must change the answer, and changing only presentation must preserve the answer. Check semantic correctness separately from structural validity. Independent replay of an incorrect interpretation can still pass. Quarantine failed methods and preserve the unmodified outputs, including omissions. See the [decoder checks](../../docs/matched-pilot.md#decoder-acceptance).

## W043 · Trace a dependency from its specification to a real example

2026-12-15 · Owner direction

Before comparing or adapting a component, read its primary design references and implementation. Record what the authors describe, what the pinned version contains and what a concrete execution shows. Preserve discrepancies. Reproduce the native interface before changing the adapter. Have a reviewer independently trace one example from input through the raw result to the decision. Report which conclusions cover only our adapter. The [architecture audit](../../docs/ranker-architecture.md) applies this rule after a custom interpretation went untested.

## W044 · Isolate a change before attributing a gain

2026-12-15 · Implementation · Owner direction

**Trigger.** A combined result could hide the contribution of each subsystem. An implementation change also introduced a numerical difference.

**Decision and tradeoff.** Separate components behind stable input and output contracts. Save each component's output and the combination rule. Rerunning the earlier baseline on the new backend costs additional computation and gives a cleaner estimate of the input change.

**Reusable procedure.** Freeze examples, define a primary comparison, change one component, then replay each component alone and in combination. Isolate defaults and tie handling that could quietly reuse a removed signal. Preserve paired differences, check concrete examples, and separate illustrative judgments from acceptance evidence.

**Evidence and outcome.** The [independent comparison](../../docs/ranking-heads.md) records a shared backend replay and a tie sensitivity check.

## W045 · Distinguish the experiment default from a serving release

2026-12-15 · Implementation · Owner direction

An owner may select a research default before release criteria are met. Give that default a runnable entry point, keep its predecessor available on the same inputs and provide a one-command comparison for users. Verify both cached replay and fresh execution when practical. Record the scope in the handoff so future sessions compare against the selected default while leaving deployment decisions separate. See the [experimental default](../../docs/ranking-heads.md#experimental-default).

## W046 · Reproduce a dependency warning against the reference artifact

2026-12-15 · Verification · Observed practice

**Trigger.** A library recommended changing a setting during a working experiment.

**Decision and tradeoff.** Check the suggested setting against the pinned artifact before adopting it. This adds a replay but protects existing comparisons from an unnoticed change.

**Reusable procedure.** Inspect the installed detection logic, reproduce the warning, compare default and explicit alternatives on frozen real inputs, then scope the verified setting to the affected component. Keep a repeatable check for upgrades.

**Evidence and outcome.** The [tokenizer replay](../../docs/ranker-architecture.md) found 21 differences with the suggested setting and zero with the explicit release-compatible setting.

## W047 · Retire misleading results without losing reproducibility

2026-12-15 · Integration · Owner direction and observed practice

**Trigger.** The owner asked to remove invalid experiment results and make the current design and measurements visible at the repository entry point.

**Decision and tradeoff.** Keep the current command, scope, baseline and evidence together. Replace obsolete reports with a short explanation and revision-specific links. Preserve reusable pipelines, counterexamples and training contracts. Historical reproduction may require checking out that revision.

**Reusable procedure.** Inventory tracked documents and outputs, trace imports and command references, and divide the review by path. Remove isolated probes only after checking dependencies. Replay the current baseline and verify links, anchors and examples before publishing.

**Evidence and outcome.** The [retirement index](../../docs/retired-experiments.md) documents exclusions. The [README](../../README.md#benchmark) records the current comparison and its limits.

## W048 · Verify commit attribution before publishing

2026-12-15 · Integration · Owner direction

**Trigger.** Commits used a tool identity instead of the owner's requested GitHub identity.

**Decision and tradeoff.** Use the requested account and its verified GitHub noreply address in local repository configuration. Leave previously published history intact.

**Reusable procedure.** Check existing settings first. Verify the author and committer separately before committing, inspect the resulting commit and confirm remote attribution. Avoid command-level overrides that bypass the chosen configuration.

**Evidence and outcome.** [Agent instructions](../../AGENTS.md#resume-and-scope) now include the identity check.
