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
