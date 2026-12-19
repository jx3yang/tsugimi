# Semantic ID foundation

M2 · C5, C9–C13 · 2026-12-19 · CPU indexing and validation under the [experiment contract](experiments.md). The codebooks group works by content. They do not predict a user's next item. No neural weights, serving endpoints or demo changed.

## Reproduce privately

Use a checkout with the [frozen title artifacts](../anime-benchmarks.md#reproduce-locally), private SQLite catalog, matching vectors and semantic environment. Build in a new directory under ignored storage. Keep all matrices, paths, IDs and split records local.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
p=.tsugimi/sid-v1-stable
.venv/bin/python -m pytest -q tests/test_sid.py
.venv/bin/python -m training.sid.build "$p"
.venv/bin/python -m training.sid.build "$p" --verify
.venv/bin/python -m training.sid.report "$p"
```

The builder refuses to overwrite a directory. A failed build without a manifest is incomplete. Verification checks the manifest version, seed, split and vector identities, file checksums, and fit and index membership. To reproduce every metric, rebuild in a different directory and run `diff -qr` on the two directories with the same numerical environment. Verification alone trusts the summary fields. The report separately computes prefix support, structure and one extra balanced assignment step per level.

## Phase 0

[Split preparation](../../training/sid/splits.py) verifies upstream digests and reconstructs the training exclusion set. The baseline replay matched 100,000 Hybrid positions on 1,000 resolved queries including 112 complete misses. Scores are 0.2194 nDCG@10, 19.39% Recall@10 and 59.03% Recall@100. Nine queries still need clarification under the studio parser. A separate supervisor reproduced the baseline and 69,900 training positions.

Sort families by a salted hash within category and audience groups and rotate across five folds. Each reference is validated once. Recompute one-hop quarantine from original source links. Remove blocked families from training queries, positives and every fit-time item before quantization. Keep validation positives intact. Indexing occurs only after fitting.

| Scope | Fit works | Indexed works | Fit queries | Positive edges | Validation queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fold 0 | 3,140 | 3,379 | 527 | 2,020 | 140 |
| Fold 1 | 3,148 | 3,379 | 524 | 1,886 | 140 |
| Fold 2 | 3,153 | 3,379 | 536 | 2,109 | 140 |
| Fold 3 | 3,126 | 3,379 | 524 | 2,048 | 140 |
| Fold 4 | 3,157 | 3,379 | 514 | 1,973 | 139 |
| Outer | 3,379 | 5,911 | 699 | 3,128 | 1,000 |

## Phase 1

The [quantizer](../../training/sid/index.py) uses three residual levels, seeded initialization (11) and stable work order. Each centroid chooses the closest remaining works up to its quota. Quotas differ by at most one. Stop when assignments repeat. Fail if a level has not stabilized within 512 iterations. The initial 30-step pilot still changed 188 first-level assignments at width 16 and 117 at width 32. Discard those pilot bundles. Stable assignments establish a fixed point of this procedure, with no guarantee of globally optimal clusters.

Append withheld works in ID order by nearest residual assignment. Shared addresses retain all members. The unique variant locks the fit addresses first and resolves collisions by minimum squared distance across all unused centroid sums. Lexicographic path order breaks exact ties. When appending in later releases preserve all prior locked paths. A fresh rebuild can change codes, so pair every decoder with its own manifest.

### Using an index

[Build and load](../../training/sid/build.py) store centroids, iterations, fit boundary, ordered IDs and codes. Load the restricted trie during training. Candidates in a shared leaf must all be scored or explicitly tied. The request mask removes denied families and hides previews where eligible released works exist. The final page quota and family ranking belong to the future scorer.

```python
from pathlib import Path
from training.sid import build, splits

engine, groups = splits.prepare()
group = groups["fold-0"]
model, trie = build.load(Path(".tsugimi/sid-v1-stable"), "fold-0", group, "unique-32", fit=True)
row = group["train"][0]
masked = trie.restrict(set(group["fit_ids"]), engine.family, {row["family"]}, engine.upcoming)
assert all(engine.family[i] != row["family"] for i in masked.paths)
prefix = ()
while len(prefix) < 3:
    prefix += (masked.allowed(prefix)[0],)
assert len(masked.members(prefix)) == 1
```

The snippet walks the first legal branch as a smoke check. A future decoder will score the allowed children. Handle an empty root explicitly. Use `fit=False` only for the corresponding validation universe. Shuffle control paths separately on each side of the fit boundary. Never expose held candidates in a training softmax.

## Results on the private snapshot

Two full builds produced byte-identical manifests and 18 matching bundles. All 36 balanced levels across two widths and six scopes stabilized within 101 iterations. Repeating one assignment step with earlier levels fixed changed zero codes. The outer catalog has 5,911 works including 2,532 appended after fitting.

| Index | Paths occupied | Works in shared leaves | Largest leaf | Appended works with a fit-time two-token prefix |
| --- | ---: | ---: | ---: | ---: |
| Shared 16 | 1,705 | 5,164 | 134 | 1,649 |
| Shared 32 | 3,633 | 3,375 | 50 | 1,472 |
| Unique 32 | 5,911 | 0 | 1 | 2,186 |

For 256 evenly spaced anchors in stored order, measure how often the ten nearest other works by frozen embedding cosine share the first token. Unique 32 gives 42.81% versus 3.83% with separately shuffled fit and appended assignments. Shared 16 gives 43.95% versus 6.68% and shared 32 gives 39.77% versus 3.24%. This is a check on local geometry using the same vectors that produced the codebooks. It cannot establish relevance.

Every appended unique path is necessarily new. Even with shared prefixes, a trained decoder must learn to generalize. Next test exact catalog probabilities and a matched dense control on inner folds. Compare the unique variant with shared 32 using a content scorer at collisions. Include the shuffled control. Hold model selection on the inner folds and keep current studio recommendations unchanged.
