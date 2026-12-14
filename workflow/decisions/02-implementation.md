# Implementation and verification

## W013 · Start with a bounded, runnable path

2026-12-14 · Owner direction and observed practice

The owner asked for review followed by implementation. The agent reconciled conflicting phase boundaries by delivering a minimal user interface early and recording the deferred production requirements. This exercised W011. A small fixture let the team test a complete journey without acquiring real data. The cost is that scale and real-world quality remain unknown. See [status](../../docs/status.md).

## W014 · Confirm the test can catch a regression

2026-12-14 · Observed practice

A passing suite alone gives limited evidence that it detects an important failure. Introduce a targeted defect in a disposable copy, rerun the relevant test and inspect the specific failure. Restore nothing in the working tree because the copy is isolated. The skipped-page mutation failed [the restart test](../../tests/test_flow.py) as intended. This extra check costs time and should target important invariants.

## W015 · Separate environment failures from product failures

2026-12-14 · Observed practice

A web test stalled under isolation. Bound the run, examine the stack, repeat the same offline check in an authorized environment and confirm the result through a real loopback request. Document both outcomes without weakening the assertion. [Verification evidence](../../docs/status.md) records the test conditions. Broader execution permission is a tradeoff and must follow the environment's rules.

## W019 · Separate approval to experiment from approval to spend

2026-12-14 · Observed practice

When asked to explore a metered dependency, check the provider contract and build a deterministic test double first. Exercise the request boundary, disabled mode, malformed outputs, fallback and budget exhaustion. Require a deliberate live option and explicit call limit. Report mock evidence separately from service quality or savings. This preserves reproducibility while leaving real interoperability to an authorized live test. See the [experiment record](../../docs/experiments.md#experimental-typesafe-jev-decisions).

## W020 · Verify a product rename before publishing

2026-12-14 · Observed practice

The owner selected a new product name before the first remote push. Update distribution, imports, entry points, UI, diagrams, lockfile and docs together. Preserve historical reference names and keep old local data accessible through an explicit path. Keep the checkout path stable while other worktrees depend on it. Confirm a clean wheel install and the documented CLI examples before publication. Report local verification and remote publication separately.

## W022 · Verify optional capabilities independently

2026-12-14 · Observed practice

A new optional runtime can silently become required if developers only test fully provisioned environments. Verify the minimal and expanded installations separately, record intentional skips and run at least one real integration case against a versioned artifact. Separate asset provisioning from runtime to keep repeated checks offline. This costs a second install and test pass. The [two-profile checks](../../scripts/check) caught an HTML assertion that matched placeholder text instead of result links.
