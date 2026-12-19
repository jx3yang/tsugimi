# Can Tsugimi generate the right anime directly?

Use the [training roadmap](training.md) for the next swarm and the [experiment contract](experiments.md) for evaluation. Training is deferred.

M2 · C5, C9–C13 · Research plan, 2026-12-17 · Baseline `0ade41c`. No fit, serving, demo or dataset migration in this change. See the [original paper audit](paper.md), [related systems](related.md) and [experiment contract](experiments.md).

**2026-12-19 update.** The [index foundation](foundation.md) covers all 5,911 eligible works. Neural retrieval and ranking remain untested.

**Start with a resolved anime and no user account.** Given “anime like X”, can a small generator find relevant families that Hybrid misses, within the same 100 slots? Then measure whether those gains survive reranking. A separate experiment asks whether the generator can order the whole catalog itself. Session generation comes last because the available suggestions have no order.

## What changes from OneRec

[OneRec §3](https://arxiv.org/html/2502.18965v1#S3) encodes a sequence of positive interactions. Behavior-aligned video vectors provide the material for semantic IDs (SIDs). The decoder generates a session, and a learned reward guides preference alignment. A stored personal embedding is unnecessary for our first test. The missing evidence is which things viewers saw together, in what order, and how they responded.

[UniSearch](https://arxiv.org/abs/2509.06887) gives a closer precedent for conditioning generation on a query. It jointly learns the item encoder and generator. Freeze our first codebook so that retrieval errors can be separated from identifier drift. [OneSearch](https://arxiv.org/abs/2509.03236) combines query-aware item indexing with user behavior. Borrow the test of whether item codes preserve requested attributes. Defer the history inputs.

| Available input | Possible target | Claim it can support |
| --- | --- | --- |
| One resolved title, metadata and synopsis | Directed community suggestions | Anonymous similarity retrieval |
| Free text and verified constraints | Independently assessed candidate sets | Mood and premise fit, once graded |
| Three explicitly supplied favorites | Remaining likes in a masked static profile | Co-preference reconstruction |
| Future consented exposures and responses | A subsequent list with outcomes | Session quality and preference learning |

Keep these tracks separate. The [archived ratings](../profile-replay.md) support a real three-favorite experiment now. They lack watch order and exposure logs. Never manufacture history by sorting ratings or treating the recommendation file order as a session.

## Architecture to test

```mermaid
flowchart TD
  C[Training-side anime descriptions and genres] --> Q[Balanced residual quantizer]
  Q --> F[Frozen codebooks]
  F --> I[Assign all eligible works at index time]
  I --> T[Valid prefix tree and work lookup]
  U[Request] --> P[Existing resolver and explicit constraints]
  P --> E[Fixed evidence encoder]
  E --> G[Small conditional SID decoder]
  T --> G
  P --> H[Hybrid retrieval]
  G --> A[Direct top 10]
  G --> B[SID top 100]
  H --> M[Hybrid, SID or budgeted union]
  B --> M
  M --> R[Same independently fitted ranker]
  R --> Z[Top 10]
```

One work gets a short code. For example, a hypothetical path `[5, 12, 3]` selects a series of residual centroids. If two works share a code, score both using their content at that leaf. Resolve the result to a stable work ID, then deduplicate by family. Prefixes need not describe a genre. Measure what they preserve. A generator returning one item per path with a score can order a list directly. It cannot yet condition item two on item one. That requires a separate slate experiment.

## Why the first model must handle unfamiliar answers

We rechecked the [anime split](../anime-benchmarks.md#single-title-retrieval). The 699 training references provide 3,128 unordered positives across **730 target families**. Median positives per reference are three. Only 80 references have ten or more. Among 9,137 evaluation targets, 5,498 never appear as training targets. On 232 of 1,000 requests there is no overlap at all.

The maximum macro recall of a system restricted to those 730 families is **37.38% at any depth**, below Hybrid's observed **59.03% Recall@100**. Even a perfect reordering of that restricted vocabulary cannot win. Test the full catalog and break results down by training exposure. An addressable code alone does not ensure the decoder can find it. [Temporal SID research](https://arxiv.org/abs/2607.21101) motivates checking prefix support separately from item visibility.

| Snapshot scope | Works | Families | With plot | With audience evidence |
| --- | ---: | ---: | ---: | ---: |
| Permitted for fitting before inner split | 3,379 | 2,433 | 2,960 | 1,305 |
| Expanded evaluation catalog | 5,911 | 3,631 | 5,304 | 3,162 |

There are 596 evaluation works with neither plot nor audience evidence. Preserve the existing genre and text fallback with missing flags. Track missingness for each retrieval arm. Reproduce the target ceiling locally from the pinned private split.

```sh
.venv/bin/python - <<'PY'
from statistics import mean
from training.anime_titles import OUT, SPLITS, s
def read(name):
    path = OUT / (name + ".jsonl")
    assert s.digest(path) == SPLITS[name]
    return [set(r["labels"]) for r in s.lines(path)]
train, test = read("train"), read("eval")
seen = set.union(*train)
print(len(seen), sum(len(t - seen) for t in test), sum(t.isdisjoint(seen) for t in test))
print(mean(len(t & seen) / len(t) for t in test))
PY
```

## Order of work

| Step | Parallel work after dependencies | Acceptance and stop rule |
| --- | --- | --- |
| 0 · Contract | Data owner freezes splits and evidence. Evaluator independently reproduces ceilings, Hybrid and adversarial fixtures. | Exact agreement on inputs, masks and metrics before fitting anything. |
| 1 · IDs | Index owner builds content codes and shuffled controls. Decoder owner tests toy tries. Baseline owner builds a matched dense control. | Every eligible work reachable exactly once, no banned fit rows, valid decoding and exact score parity on toys. |
| 2 · Retrieval | Train the small model and controls on inner folds. Compare full enumeration, constrained beams and Hybrid union. | Advance only a reproducible candidate gain under the registered criteria. Record negative findings. |
| 3 · Ranking | Compare direct generation with a shared clean reranker. A separate worker may build the three-like replay on a disjoint split. | Verify first-page metrics and additional retrieval cost. Reject benefits due to a larger pool or label exposure. |
| 4 · Language | Build fresh blinded discovery judgments before training a query adapter. Keep the [soft-tag study](../soft-tags.md) separate. | Demonstrate intent fidelity and independent relevance. No proxy session claims. |
| 5 · Slate | Study list conditioning on ordered preferences when they exist. | Defer personalized DPO, reward learning and MoE until feedback and scaling evidence justify them. |

**Decision after the pilot.** If SID adds useful candidates, keep it as an optional retrieval source. If direct ranking also wins under the same constraints and cost, evaluate replacing the cascade separately. If a plain dense model matches it, retain the simpler retriever. The current studio stays available throughout.
