# Do shared audiences help the metadata ranker?

M2 · C5, C10–C13 · 2026-12-16 · CPU development protocol before scoring

**Hypothesis.** Adding audience overlap, support and missingness improves family nDCG@10 over metadata alone on the [119 development requests](ranking-heads.md#experimental-default). The primary pool is Hybrid 100. Test transfer to the [same requests plus 20 popularity-penalized walk additions](union-replay.md) separately. Within a pool both arms receive identical ordered candidates, metadata, initialization, training examples and shuffle order. Neither arm consumes synopsis scores. The new fit contexts invalidate the old cached Jina scores. Hybrid and the frozen Jina-MLP are contextual references on the original lists only.

**Training.** Read the full strict training partition from `training.supervision.load()`. Require 100 candidates per list, no reference-family collisions and no development seed family anywhere in fit. Normalize within each list the maximum log2(1 + vote count) per family for observed 2022 suggestions with ≥3 votes. Unsupported alternatives compete for mass. They have no observed dislike label. Fit the existing [listwise MLP](../training/fusion.py) from scratch with six inputs, eight biased ReLU units and a bias-free scalar readout. Train both layers by AdamW at 0.01 with 0.01 weight decay, 64 lists per batch for 40 epochs. Average the logits from seeds 17, 29 and 43. No tuning, teacher, external API, serving change or evaluation label in the feature pipeline.

**Features.** Reuse metadata similarity, rating and entry adjustments. Derive three additional values from the [pinned July 2025 graph](../evals/retrieval/ratings_graph.py). For c shared fans and item degrees a and b, use c / sqrt(ab) × c / (c + 50), ln(1 + c) and a missing flag. A missing item or fewer than ten shared fans makes both numeric fields unavailable. Impute their means over observed training slots, then standardize each column using training data. Zero all three standardized audience fields in the matched metadata arm. Example with a = 100, b = 400, c = 50 gives 0.125, ln(51), 0. All candidates can receive evidence regardless of retrieval source. No user identifiers, timestamps, recommendation edges or pool rank enter the MLP.

**Gates.** Before fitting, check a raw graph row independently, hand-check the list loss and verify gradient, ID and missing-value behavior. Save predictions and check checkpoint reload before opening development votes. Report mean nDCG@10, Recall@10, pool recall and paired 95% intervals using 10,000 request bootstrap draws with seed 42. Require a strictly positive primary nDCG lower bound and no mean Recall@10 decline before testing the feature set with semantic fusion. Keep any walk transfer results exploratory. Stop on input mismatch, nonfinite values or changed membership. One CPU fit per arm per seed. These are reused development requests and the ratings source is newer than the suggestions. Temporal generalization and human satisfaction remain untested.

## Reproduce the CPU experiment

Use a private checkout with the [pinned graph archive](feedback-sources.md), semantic extras, SciPy 1.18.1 for Python 3.14, the research Torch environment and the strict [training lists](../training/supervision.py). The graph build creates an item-only 7,197 × 7,197 matrix of integer fan counts. No profile IDs are saved. Keep all outputs under the ignored `.tsugimi/cf-fusion-v1` directory. The build and fit commands refuse to overwrite saved artifacts. Use `report` alone to verify existing outputs.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TMPDIR="$PWD/.tsugimi"
PYTHONPATH=src:.cache/cf-libs .venv/bin/python -m training.cf_graph
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
py=.cache/student-env/bin/python
"$py" -m pytest -q tests/test_cf_graph.py tests/test_cf_fusion.py
"$py" -m training.cf_fusion check
# Pause here for independent verification of the input evidence.
"$py" -m training.cf_fusion fit
"$py" -m training.cf_fusion report
```

The [graph builder](../training/cf_graph.py) verifies source and matrix hashes. The [runner](../training/cf_fusion.py) checks the list IDs, excludes reserved families from training, verifies candidate permutation behavior and checks the uniform loss against log(100). Each 64-parameter MLP produces a scalar per candidate. Both arms train on identical batches with the same initialization per seed. The zeroed control inputs make their 24 outgoing weights inactive. The listwise loss couples all scores. At inference sort by descending mean logit and break ties by ascending catalog ID. The report reloads all six checkpoints and verifies both sets of logits before computing metrics. Reordering cannot change pool recall.

## Input audit

The [registered protocol](https://github.com/jx3yang/tsugimi/commit/8ff7cc6) predates scoring. The strict fit partition contains 632 distinct reference families, 1,886 supported slots and no development or reserved seed families anywhere in the 63,200 slots. Audience features were available for 28,030 training slots (44.4%), 8,090 of 11,900 baseline development slots (68.0%) and 10,470 of 14,280 expanded development slots (73.3%). All 2,380 additional walk candidates had direct support. A model can learn the association of coverage with historical recommendations. Evaluate on new and less popular titles before generalizing.

For *Attack on Titan* and the first Hybrid candidate *Koutetsujou no Kabaneri*, the graph contained 610,708 and 19,753 eligible fans, with 13,079 shared. The six raw features in the 100-candidate run were [0.218332, 0.065659, 0, 0.118627, 9.478840, 0]. The metadata feature became 0.224469 on the longer list because of within-list IDF. For the first training candidate the last three inputs were [0, 0, 1]. Both numeric fields become zero after mean imputation and scaling, while the standardized missing flag remains available to the audience arm.

An independent reviewer reconstructed that pair from the raw ratings. The reviewer also reproduced the first two training lists' initial loss of 4.866642 and the parameter gradient norms 0.810640, 0.330730 and 0.899526 before fitting. Reversing the candidate presentation preserved remapped predictions. Synthetic tests verify a swap changes the direction of both metrics, tied support yields equal target mass, and altered IDs or saved logits fail replay.

## Development results

**Proceed to the matched frozen-Jina study.** The primary nDCG interval excludes zero and mean Recall@10 increased. The release default stays unchanged. This study isolates audience features within the metadata MLP. The older [Jina-MLP benchmark](ranking-heads.md#experimental-default) on Hybrid 100 achieved 0.4300 nDCG and 32.54% Recall@10 on these requests, but used a different fitting partition.

| Ordered pool | MLP inputs | nDCG@10 | Recall@10 | Pool recall |
|---|---|---:|---:|---:|
| Hybrid 100 | Metadata | 0.40326 | 29.83% | 69.04% |
| Hybrid 100 | Metadata + audience | **0.56365** | 43.07% | 69.04% |
| Walk 120 | Metadata | 0.40759 | 30.60% | 81.44% |
| Walk 120 | Metadata + audience | 0.56198 | **44.52%** | 81.44% |

Paired mean changes with 95% intervals and request counts in win/loss/tie order. Recall differences are percentage points.

| Pool | Δ nDCG@10 | W/L/T | Δ Recall@10 | W/L/T |
|---|---:|---:|---:|---:|
| Hybrid 100 | +0.16039 [+0.13356, +0.18746] | 101/14/4 | +13.25 [+10.82, +15.80] | 89/3/27 |
| Walk 120 | +0.15439 [+0.12529, +0.18439] | 99/17/3 | +13.92 [+10.99, +16.96] | 86/7/26 |

On Hybrid 100, the *Attack on Titan* query kept *Fullmetal Alchemist: Brotherhood* first. *Demon Slayer* and *Death Note* replaced *The Promised Neverland* and *Vinland Saga* at positions two and three, raising nDCG from 0.6549 to 0.6875. For *Happy Sugar Life*, moving *Mahou Shoujo Site* to first helped raise nDCG from zero to 0.6157. The worst regression occurred for *Hanbun no Tsuki ga Noboru Sora*, where *True Tears* displaced *I Want to Eat Your Pancreas* at first and nDCG fell from 0.2501 to 0.0753.

The private predictions SHA-256 is `7bdd302f6b63168484b866f886f9d8e9ce556efb8f2fbcfa1a6b08f8a700dae7`. Reloading all six checkpoints reproduced every saved logit exactly on the pinned CPU runtime. This association may reflect shared popularity and coverage biases between community sources. Reusing the 119 requests precludes an independent test claim.

The independent supervisor reconstructed the features, logits by direct matrix multiplication, gains from the raw suggestion file and all four bootstrap comparisons. The results matched.

## Follow-up protocol for frozen Jina

Registered separately after the audience experiment and before fitting any semantic combination. M2 · C5, C10–C13. No new retrieval experiment, projector fitting, teacher calls, additional supervision or serving changes.

**Hypothesis.** Within the same 632 strict training lists and 119 Hybrid 100 development requests, the frozen Jina synopsis score and missing indicator improve family nDCG@10 given metadata and audience evidence. Test the following three arms. All use the same eight inputs with unavailable columns zeroed after standardization. Refit all arms from scratch to match parameter counts, batch order and initialization.

| Arm | Metadata (3) | Audience (3) | Jina (2) |
|---|---|---|---|
| audience | yes | yes | zero |
| jina | yes | zero | yes |
| combined | yes | yes | yes |

Each MLP has 80 stored parameters (8 × 8 hidden matrix, 8 biases, 8 output weights). Preserve the same loss, optimizer, seeds, 40 epochs, training-only scaling, checkpoint verification and paired bootstrap as above. Use only the released BF16 projector on 101 marker states from the [strictly rebuilt contexts](supervision.md). Strip any per-list imputation for missing plots. Use the observed training mean and an explicit missing indicator. Require all 119 release score vectors to reproduce the existing dev benchmark within 0.0001 and remapped top tens to agree. Never fall back to old training scores. No development labels are opened by the new runner before saving and replaying predictions.

**Decision.** Primary difference is combined minus audience on family nDCG@10. Require a positive lower 95% bound and no mean Recall@10 decrease to advance Jina as an additional feature. Report combined minus jina as secondary. Preserve raw means for all three arms, pool recall, wins, losses and ties. If a check fails, stop and record it. Inspect missingness and regressions separately. The older six-input models are context only. Restrict computation to one frozen projection per complete context per invocation and nine CPU fits. No automatic promotion. Independent replay is still required.

### Follow-up commands

Use [the frozen comparison runner](../training/cf_jina.py) in the same private research environment as above. Require the 632 full-training and 119 development [marker caches](../training/projector_cache.py) on the exact ordered lists. Fold-specific caches and fitted projector weights do not enter this experiment. Each invocation uses CUDA for only the shared release projector and CPU for the MLPs. No transformer pass is needed after extraction.

```sh
unset CUDA_VISIBLE_DEVICES
"$py" -m pytest -q tests/test_cf_jina.py
"$py" -m training.cf_jina check
# Review the parity and missingness checks before fitting.
"$py" -m training.cf_jina fit
"$py" -m training.cf_jina report
```

The runner checks cache completeness, validates the saved states, restores missing synopsis slots and displays one raw row per split in metadata, audience, synopsis order. Compare the first six inputs with the rows in the input audit above. The fit command writes nine checkpoints and the combined prediction manifest to `.tsugimi/cf-jina-v1`. The report verifies the ordered IDs, hashes of both complete feature tensors, scaling, checkpoint hashes and logits before evaluating. Inspect both paired deltas and report a failed primary criterion even if the secondary comparison is positive.

The first CPU diagnostic used the frozen BF16 projector on one cached list per partition. The first training list had two missing passages and its first semantic cosine was −0.075378. All 100 first development slots had descriptions. The first cosine was 0.248619 and release parity passed for that list. The full runner rejected an incomplete cache before fitting. These checks establish the input shape only. The complete CUDA comparison follows.

### Three-way results

On the same 119 development lists, each model used the same 632 training lists, eight input slots, three seeds and 100 ordered candidates. Inactive features were zeroed after standardization. All three arms used metadata. The semantic head used released Jina weights. The earlier six-input audience comparison used a different initialization and is excluded from these paired deltas.

| Additional features | nDCG@10 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: |
| Jina synopsis | 0.43336 | 32.78% | 69.04% |
| Audience | 0.56010 | 43.02% | 69.04% |
| Audience and Jina synopsis | 0.58282 | 44.04% | 69.04% |

The primary comparison passed the review gate. Adding Jina to the audience arm improved nDCG@10 by 0.02272 (paired 95% interval +0.00890 to +0.03676, 74 wins, 32 losses, 13 ties). Recall@10 rose 1.02 percentage points (−0.61 to +2.46, 26 wins, 13 losses, 80 ties). The recall gain is uncertain. Adding audience features to the Jina arm improved nDCG@10 by 0.14946 (+0.12388 to +0.17554) and recall by 11.27 points (+8.73 to +13.89).

The [independent replay](swarm-audit.md) confirmed 1,621 missing training passages and 128 missing development passages, reproduced all nine checkpoints and recovered the paired deltas from raw votes. Private prediction SHA-256 is `5992e36d24d15dd444ce0214a085a2d5d80f48094a27d972ff02fe0aed13e8ce`. Retain the semantic head for further study. The development set has been reused and audience data postdate the labels. This result does not authorize a default change or establish the effect of fine-tuning.
