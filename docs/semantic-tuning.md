# Fine-tuning Jina for anime synopsis similarity

2026-12-16 · Proposed M2 experiment · C5, C10–C13 · No training started

**Decision we want to make.** Does adapting the shared similarity projector improve the ranking of stories on the same 100 candidates? Then test whether the improvement survives fusion with metadata. The [120-candidate study](union-replay.md#results) changed candidate membership and context. It did not establish that semantics caused the missed recommendations. Keep retrieval, collaborative features, teacher generation, multi-title requests and serving changes out of the primary study.

## 1. Freeze the comparison

Use the [pinned model and native example](ranker-architecture.md#jina-reranker-v35), [fit contract](ranking-heads.md#fit-contract) and [evaluation protocol](golden-dataset.md#operational-evaluation-without-human-labels). Record code and asset hashes, environment, budgets, split, commands and reviewer before execution.

- Input is one reference synopsis and the 100 ordered candidate synopses in one native context, without optional instructions. No titles added, tags, ratings, votes, retrieval scores or CF evidence. Preserve empty passages and discard their scores. Reject missing reference text, unexpected markers, truncation or multiple blocks.
- Extract one trailing query state and 100 passage states at the final layer, before projection. Apply the same bias-free 1024 → 512 → ReLU → 512 projector to each state. Return 100 cosine similarities, higher first, with stable ID mapping and incumbent tie handling. Neither text generation nor vocabulary logits enter the score.
- First reproduce the existing 119-query development results. Frozen synopsis alone scored 0.1985 nDCG@10 and 17.15% Recall@10. Frozen Jina with learned fusion scored 0.4300 and 32.54%. Match the original order and missing-value rules. Compare semantic heads using each slate's mean for missing scores. For fusion use each checkpoint's training mean and missing indicator. Preserve Hybrid's original ordering as a reference.

## 2. Audit supervision before fitting

The old training recipe found **695** eligible seed families and 2,376 qualifying slots among 6,400 single-title training intents. The 10,000 synthetic requests test routing and mechanics. They supply no relevance labels. Historical community recommendations measure audience preference, which can reflect popularity or genre even when plots differ. No human evaluation is available.

1. Assign seed families before pooling. Keep paraphrases, adaptations and reversed supervision together. Permanently designate the 119 as development. Keep sealed judgments inaccessible. Publish counts of eligible families, supported slots, missing plots, repeated candidates, mirrored edges and exclusions at each step.
2. Rebuild training lists excluding development and reserved seed families **before attention**. The earlier loss masked 6,355 development-family slots, but their text still influenced other states. Backfill from the same deterministic Hybrid order, exclude the seed franchise, deduplicate families and recompute targets. Drop underfilled lists and lists with no supported nonempty passage. Hash complete ordered inputs for both arms. Inspect splits using IDs without opening held-out labels.
3. Within training, use five deterministic family folds (hash canonical family ID with seed 42). Remove fold-held seed families from each fit context and supervision, including mirrored edges. Use identical remaining lists for both models. Select epochs only by mean out-of-fold semantic nDCG. Refit on all eligible training data for that epoch count. Use only out-of-fold semantic scores to train downstream fusion. Record fold attrition and score-scale drift.
4. Treat the first run as a pilot. For scale, inventory additional permitted recommendation edges and distinct eligible seeds, then build learning curves at 100, 300 and all available training families using nested subsets. Target 10,000 independently supervised requests across future sources. Report unique families separately. Never count permutations as new labels. If coverage stalls, propose a separately versioned, synopsis-only listwise teacher study with the same evidence and blind controls. Keep synthetic supervision separate from evaluation.

## 3. Train the projector first

**Hypothesis.** Frozen contextual states contain useful story information, but the release cosine geometry may favor literal matches over narrative parallels. Start from release weights. Train only `projector.0.weight` and `projector.2.weight` (786,432 parameters, about 0.13% of the model). Freeze all 28 transformer blocks, token embeddings and normalization. Cache private pre-projection marker states keyed by model, tokenizer, input IDs, order, masks and precision. Never reuse a state for a different list. Existing cosine files cannot train this projector.

For each list, restrict the objective to nonempty eligible passages. Use one candidate per family. Let g be log2(1 + maximum observed recommendation count) at three or more votes and zero otherwise. Normalize g within the list to obtain p. Unobserved candidates compete for probability mass but carry no explicit negative judgment. Let q and r be softmax distributions over tuned and released cosines respectively, each divided by 0.05 before softmax.

```text
loss = mean over requests [ −Σ pᵢ log qᵢ + 0.1 KL(r || q) ]
```

The first term rewards assigning mass to supported alternatives together. The second discourages drift on sparse lists. Report both losses and score spread. Temperature affects optimization only. Pass raw cosine to ranking and fusion. Preserve ties in target mass.

Proposed fixed recipe: FP32 projector and loss, AdamW, learning rate 0.00003, weight decay 0.01, gradient norm cap 1, 16 complete lists per update, up to five epochs, seeds 17/29/43. Shuffle requests only. Use the earliest epoch maximizing the pooled fold metric averaged across seeds. Average the three final cosine outputs per candidate. Report individual seeds. No sweep on the 119. Cap the pilot at one local GPU, one verified cache per unique context, 15 fold fits and three refits. Estimate time, disk and peak memory on 32 lists before scaling. Pause if projected GPU time exceeds eight hours or cache exceeds 10 GiB. Learning curves require a separate budget.

## 4. Gates before scale

- Independently trace a real input from raw synopsis to marker indices, projected vectors, cosine and ranked IDs. Compare the native release, existing scorer and zero-update training path on normal, longest and missing-text lists. Require identical IDs, finite scores and maximum cosine error ≤ 0.0001. Investigate any top-ten change before proceeding.
- On sanitized fixtures swap reference plots, swap passage texts while preserving IDs, reverse presentation and include an empty passage. Verify expected matching stories follow the text, correct ID remapping and zero loss weight for missing rows. Log order sensitivity separately. Test deliberate marker corruption and stale cache rejection.
- Verify hand-computed targets and list loss, finite nonzero gradients in both matrices, unchanged frozen hashes, falling loss on eight fixed lists and save/reload parity. A shuffled-label control should lose its advantage on unseen folds. Investigate comparable gains before claiming learning.
- An independent supervisor must reproduce the native trace, one gradient update, split exclusions and a negative case before scale. Freeze predictions before opening development votes. Recompute metrics independently from raw votes and IDs before accepting results.

## 5. Decide what moves forward

| Comparison | Fixed conditions | Purpose |
| --- | --- | --- |
| Released vs tuned synopsis cosine | Identical 100-item inputs | Primary semantic effect |
| Released vs tuned with separately refit MLPs | Identical out-of-fold rows, metadata, preprocessing recipe, loss and seeds | Incremental end-to-end value |
| Metadata alone and incumbent Jina-MLP | Same development pools | Context for gains and regressions |
| Released vs tuned on saved 120-item pools | Same ordered pool within each arm, no CF features | Secondary transfer check after the 100-item decision |

Primary endpoint is paired mean family nDCG@10 change for synopsis alone. Use 10,000 paired request bootstrap resamples, seed 42, 95% percentile intervals. Report Recall@10 against all supported families, wins/losses/ties, top-ten overlap, missingness, head/tail slices, worst regressions, latency and memory. Pool recall must be invariant. Repeat fixed-order comparisons with reversed and seeded-shuffled inputs on a preselected 20-query diagnostic subset.

Advance to fusion if the primary lower bound exceeds zero and mean Recall@10 does not fall. For a proposed default change require positive lower bounds for fused nDCG against both matched control and incumbent, no mean recall decline against either, no eligibility failures, supervisor sign-off and a fresh independent evaluation. The 119 reused queries permit development conclusions only. Otherwise retain the release checkpoint. Keep the existing runner available for rollback.

**Conditional follow-up.** If train and fold results both indicate underfitting and controlled examples show contextual failures, propose a separate run adding rank-8 LoRA (alpha 16, dropout 0.05) to attention Q and V in zero-based global blocks 26 and 27. Compare projector-only and projector-plus-adapters from identical initialization, same loss and data. Verify actual module names and trainable counts. Recompute affected states with gradients and test full-list backward memory before budgeting. If training improves while folds regress, prioritize supervision quality and coverage before adding capacity.

## Deliverables after approval

Keep code under `training/`, independent metrics under `evals/retrieval/`, sanitized fixtures under `tests/` and the report under `docs/`. Version the split builder, state extractor, trainer, evaluation and reproduction commands together. Store text, states, labels, predictions and weights privately. Record model license and data permissions before distribution. No default changes in this task.
