# M1 · First end-to-end slice

The owner authorized implementation after plan review on 2026-12-14. Use synthetic source pages for the first CLI and minimal browser path. Live collection, recruitment and paid calls remain separate. M3 expands the interface. M1 smoke data verifies mechanics only. The human pilot still needs contributors and a permitted catalog.

## Review and scope decisions

- C1/C2 use three synthetic pages and a fixed supplemental alias. The adapter accepts an AniList-shaped subset. The staging database supports interrupted replay of one input. Separate run identity, a persistent cross-provider ID map, field-level permissions, source removal and live lookup are needed before real ingestion. The synthetic ID mapping encodes medium and fixture ID. Do not migrate it as the production identity scheme.
- C4–C8 use one SQLite FTS5 snapshot and a checksum pointer. CLI and web share title lookup, weighted BM25 and filters. This deliberately brings minimal web work into M1. Stale detail links request a fresh search. Checksum verification currently reads the entire file on each request. Move that check to release loading before scaling. Atomic rename protects readers from partial files. Power-loss durability, multi-version rollback and production deployment remain future work.
- The M1 search adapter has no dense, generative, graph or behavioral dependencies. C9–C13, seed resolution and a licensed gold corpus are pending. Human assessment timing and agreement cannot be inferred from synthetic tests.

## Evidence · 2026-12-14

Local Python 3.14.4, uv 0.13.15. The first test failed on missing lam.catalog. The completed scripts/check run passed formatting, lint, mypy, 11 tests and a clean wheel install. The web test client stalled in the sandbox and passed outside with uv offline. Starlette warned about the httpx test client dependency. A temporary loopback server returned ready and filtered HTML, then was stopped. No graphical browser inspection, Python 3.12 run or hosted CI run yet.

A disposable copy with the page continuity check loosened failed test_restart as intended. Six fictional lookups produced 1.0 for each smoke metric. These are mechanical assertions. Next implement isolated catalog refresh runs and provider capability checks, then exercise a controlled retrieval comparison. The human pilot and allowed source scope remain open.
