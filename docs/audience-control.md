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

## Results

**Retain numerical overlap for the next experiment.** On Hybrid 100, adding overlap strength after popularity and coverage raised nDCG@10 by 0.12450 and Recall@10 by 10.11 percentage points. The pre-registered bounds passed. Popularity contributed an earlier gain, while the effect of a binary coverage flag alone remains inconclusive. Timing, shared source biases, unobserved recommendations and model interactions can affect these estimates. The sequence of ablations cannot isolate the causal effect of audience affinity.

| Features | Hybrid 100 nDCG@10 | Hybrid 100 Recall@10 | Walk 120 nDCG@10 | Walk 120 Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Metadata | 0.40354 | 30.02% | 0.40769 | 30.50% |
| + Degrees | 0.43621 | 32.42% | 0.44077 | 34.11% |
| + Coverage | 0.43935 | 33.25% | 0.44000 | 33.85% |
| + Overlap | **0.56385** | **43.37%** | **0.56288** | **44.45%** |

Pool recall is 69.04% on Hybrid 100 and 81.44% on Walk 120 for every arm. All controls here have eight inputs. The earlier six-input study used a different initialization and did not include marginal counts, so compare arms within each experiment.

Paired changes with 95% intervals and wins/losses/ties below. Recall changes use percentage points.

| Pool and comparison | Δ nDCG@10 | W/L/T | Δ Recall@10 | W/L/T |
| --- | ---: | ---: | ---: | ---: |
| Hybrid overlap vs coverage | +0.12450 [+0.09986, +0.15029] | 99/15/5 | +10.11 [+7.85, +12.53] | 78/6/35 |
| Hybrid coverage vs degrees | +0.00314 [-0.00469, +0.01179] | 33/46/40 | +0.84 [-0.14, +1.99] | 9/8/102 |
| Hybrid degrees vs metadata | +0.03267 [+0.01546, +0.04980] | 65/36/18 | +2.40 [+0.60, +4.23] | 43/16/60 |
| Hybrid overlap vs metadata | +0.16032 [+0.13350, +0.18724] | 100/14/5 | +13.34 [+10.85, +16.00] | 89/4/26 |
| Walk overlap vs coverage | +0.12288 [+0.09392, +0.15294] | 94/23/2 | +10.60 [+7.91, +13.45] | 77/13/29 |
| Walk coverage vs degrees | -0.00077 [-0.01042, +0.00931] | 37/45/37 | -0.25 [-1.52, +1.10] | 11/21/87 |
| Walk degrees vs metadata | +0.03308 [+0.01523, +0.05063] | 72/34/13 | +3.61 [+1.62, +5.61] | 51/17/51 |
| Walk overlap vs metadata | +0.15519 [+0.12467, +0.18686] | 100/17/2 | +13.95 [+10.92, +17.10] | 84/10/25 |

### Two examples

For *H2O: Footprints in the Sand*, coverage placed *Baka to Test to Shoukanjuu* first. It has 18,617 eligible fans and 272 shared with the reference. Overlap placed *Myself; Yourself* first, with 3,355 eligible fans and 444 shared. Both pairs pass the coverage threshold. The latter received seven observed recommendations compared with none for the former, and the full ranking rose from 0.1154 to 0.8486 nDCG@10.

For *Eve no Jikan*, the top choice shifted from *Plastic Memories* (302 shared fans, three recommendations) to *Ergo Proxy* (898 shared fans, two recommendations). The second falls just below the support threshold. The full ranking fell from 0.5826 to 0.3315. These are selected illustrations of changes among covered candidates. Viewer satisfaction remains unmeasured.

## Verification and reproduction

[Registration](https://github.com/jx3yang/tsugimi/commit/a4a9c05) preceded fitting. The supervisor reproduced graph counts from source ratings and matched initial losses within 0.000001. On the first two training lists with seed 17, losses were 4.616356, 4.568036, 4.722888 and 4.738276 respectively. The first training position has log fan counts 5.86363 and 0.0 with pair evidence missing. The first development position has log fan counts 13.32238 and 9.89111 with shrunk cosine 0.11863 and log shared count 9.47884. The supervisor independently checked all twelve checkpoints and both pools against raw labels. The private prediction SHA-256 is `fd02abd50613dce84ca6efdfa320e046e4f28aa14ef9283fc0e67ba894bc89f1`.

Use a provisioned checkout with the [verified shared-fan matrix](cf-fusion.md#reproduce-the-cpu-experiment) and [strict training lists](supervision.md#reproduction). The [runner](../training/audience_control.py) refuses to overwrite `.tsugimi/audience-control-v1`. Run only `report` to replay existing predictions.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 TMPDIR="$PWD/.tsugimi"
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
py=.cache/student-env/bin/python
"$py" -m pytest -q tests/test_audience_control.py
"$py" -m training.audience_control check
# Reproduce the input trace and gradient checks independently before fitting.
"$py" -m training.audience_control fit
"$py" -m training.audience_control report
```
