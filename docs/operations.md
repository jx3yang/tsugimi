# Proposed release and recovery runbook

The [research default](ranking-heads.md) runs via `scripts/experiment`. Its hybrid candidate pool, Jina model, trained MLP and private catalog are outside the packaged serving release. The following production procedures are targets. For current local behavior, see [catalog refresh](catalog.md) and [search](../src/tsugimi/search.py).

## Environments and configuration

The manifest declares required assets. Model cache, encoder initialization, weight checks and model rollback below apply only to releases that use them. Lexical deployments require the SQLite search artifact and FTS5 support. Verify a known alias, plot term and filtered miss before readiness. If withdrawn data remains accessible, disable affected releases immediately, including detail routes and rollback targets. Rebuild before restoring service.

- Development uses a locked Python environment, temporary data root, fixture HTTP and fake encoder. Use the [bootstrap and check commands](../AGENTS.md#local-checks). Keep real model tests in a separate cached profile. No GPU or credentials for routine work.
- Pilot and production use a single Linux host, unprivileged batch account, local disk, one writer lock, read-only search access to releases and model cache. Only the web tier accepts traffic. Start with manual invocation. Once refresh cadence is agreed, schedule the same commands with a systemd timer, prevent overlap and notify an assigned operator on failure.
- Resolve defaults then TOML then environment then CLI. Validate absolute data root, year range, policy, model revision, device, batch size, timeout, pacing, budgets and retention. Record sanitized effective config digest per run. Keep staging and releases on one filesystem. Reserve space for staging, current, previous and backup before refresh.
- Inject the selected LLM provider credential only into approved enrichment jobs via host secret store. Never include secrets in arguments, manifests, CI artifacts or logs. Rotate on exposure and revoke old values. Exclude databases, caches, local config and outputs from source control. Confirm current source access, storage, redistribution, model licensing and provider data handling before live use. Distribution defaults to software only.

## Bootstrap and refresh

1. Initialize an empty data root and run migrations. Register AniList and any supplemental providers with separate lookup, bulk and retention permissions and versioned field-use rules from [product contracts](product.md). No historic database, import command or CSV dependency.
2. Backfill both media from bulk-enabled sources only with independent checkpoints. Reconcile fetched counts against accepted, excluded and quarantined records by medium. Require complete scopes and review missing IDs. Build and validate a combined release before enabling search.
3. Start with full refresh if allowed and affordable. For delta feeds retain unchanged membership, apply explicit removals and advance the watermark in the same transaction. Periodically reconcile against a complete inventory. Do not infer deletion from a failed page. Rebuild affected releases and remove withdrawn records from caches and rollback candidates.
4. Schedule only after measuring provider budget and refresh duration. During failure keep the previous permitted snapshot available. If none exists, report unavailable and retry from the checkpoint.

## Serving profiles

Package one wheel and a pinned container image with separate commands for refresh and web. Local CLI reads files directly. Local browser mode binds loopback. Self-hosted deployments mount read-only releases and model cache into the web container and isolate the writer on a private network. Supply a Compose example, configurable port, persistent volume, optional identity proxy for private access and install/upgrade smoke checks.

For public deployment terminate TLS at a reverse proxy, apply request size, timeout, concurrency and per-client rate limits, disable public administration and redact request bodies and query strings from access logs. Restrict origin access to the proxy. Start with one warm model per host. Track error rate, queue depth, latency, memory and release age. Load-test agreed peak traffic before launch. Roll out a new process pinned to the candidate, check readiness and sample searches, switch routing and drain old readers. Reverse routing on failure only to a still-authorized release.

## CI/CD and publication

1. On reviewed tag run [gates](verification.md), build wheel once, attach lock, dependency inventory, checksums and commit provenance. Install that artifact into a versioned host environment. Preload approved weights and verify hashes. Keep previous environment and weights available offline.
2. Back up catalog before migrations. Apply migrations to a staged copy and verify schema, integrity and counts. Build a bounded candidate refresh, validate completion and compare counts, eligibility, top results and resource measurements against previous. Block unexplained scope loss. Test packaged search with network disabled.
3. Flush staged payloads and manifest, fsync files and directory, rename to immutable release directory. Verify again. After operator approval atomically replace a small current pointer via same-directory rename and sync parent directory. Readers pin one release for their lifetime. Retain previous releases until readers finish and rollback window expires. Pair compatible software and data versions in the release record.
4. Pilot with a separate data root before switching the default launcher. Log run ID, stage, version, counts, retries, rejected items, duration, cost and error class. Exclude queries, descriptions, prompts, raw responses and credentials. Alert on failed or overdue runs, integrity errors, quota exhaustion or breached approved latency/quality limits. Review coverage changes per year.
5. On failed smoke, corruption or threshold breach stop timer and promotion. Restore previous launcher, release pointer and pinned weights. If schema changed, restore verified backup into a separate root and switch writer there. Preserve failed state for diagnosis. Recheck integrity, counts and known-query ordering before resuming. On first release disable serving until a valid snapshot is ready. Record recovery time and any refresh work lost.

Release owner records target host, approved budgets, backup location, restore timing, rollback window, last successful smoke and operator contact before production. Rehearse failed promotion and database restore on disposable copies. No automatic production promotion.

## Recommendation rollout

Version retrieval channels, rewrite and ranking prompts, feature schema, trained weights, model revisions and index together. Run offline replay and synthetic dependency failures before canary. Verify local mode with network disabled. In hosted mode explicitly configure allowed inputs, provider credentials per stage, deadlines, token and request caps. Disable external processing by default. Never send histories implicitly.

Roll out one changed stage at a time. Monitor aggregate candidate coverage, invalid outputs, fallback frequency, latency and cost. Preserve the original query path during rewrite failures and fused ranking during reranker failures. Disable the affected stage on budget exhaustion. Block readiness on incompatible required models. Restore the last permitted compatible bundle on quality regression. Keep training artifacts and any consented feedback outside public serving volumes.
