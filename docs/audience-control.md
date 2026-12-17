# Does overlap magnitude help beyond popularity and coverage?

M2 · C5, C10–C13 · 2026-12-16 · Registered after inspecting the [first collaborative study](cf-fusion.md) and before fitting the following four arms.

**Hypothesis.** Given the same metadata, item popularity and binary pair coverage, the numerical strength of audience overlap improves nDCG@10. Use [strict training](supervision.md) with 632 lists, 100 ordered Hybrid candidates and 1,886 supported slots. Evaluate the same 119 development requests on Hybrid 100. The identical references with 20 additional popularity-penalized walk candidates form the secondary pool. No fitted semantic model, synopsis score, teacher or serving change.

## Design

Use the same eight-input MLP in all arms. Zero inactive columns after centering and scaling. All arms see the same ordered lists. Standardize using training data only, with the [same rating graph and shared fan counts](../training/cf_graph.py). Let a and b be eligible fan counts for the seed and candidate respectively, with zero when absent from the retained graph. Let c be the count of shared fans.

| Arm | Additional features retained on top of the previous row |
| --- | --- |
| Metadata | Metadata similarity, rating bonus and entry adjustment |
| Degrees | ln(1+a) and ln(1+b), using the graph diagonal only |
| Coverage | Pair missing flag, one if either item is absent or c < 10 |
| Overlap | c / sqrt(ab) × c / (c + 50) and ln(1+c) when covered, otherwise impute training means from covered slots |

The degrees arm can infer item availability from zero. Coverage adds one bit of pair-dependent evidence. The primary comparison is overlap minus coverage. It isolates magnitude given that bit. Also report successive changes and the overall gain over metadata. No assumption of causal attribution or order-independent decomposition.

Fit all 80 parameters from scratch with the existing [listwise recipe](../training/fusion.py). Use the same initialization and minibatch sequence across arms for each of seeds 17, 29 and 43. Optimize cross-entropy over 100 logits against normalized maximum family log2(1 + count) for at least three historical recommendations. AdamW uses learning rate 0.01 and weight decay 0.01 over 40 epochs with batches of 64 lists. The first layer has eight biased ReLU units and the scalar readout has no bias. Average raw logits across seeds and break ties by ascending catalog ID.

## Checks and decision

Before fitting, independently verify graph inputs, identical shared features, zero masks, uniform loss log(100), candidate permutation behavior and gradients. Stop on an ID, evidence, scaling or reload mismatch. Freeze predictions separately before computing metrics. Check all checkpoint outputs against saved predictions. Use 10,000 paired request bootstrap resamples with seed 42, 95% intervals and win/loss/tie counts. Require a positive lower bound for Hybrid 100 nDCG@10 and no mean Recall@10 decline before recommending magnitude features for further testing. All other comparisons are exploratory. Limit to twelve CPU fits. The newer ratings snapshot, potentially overlapping communities and repeated development cases limit interpretation.
