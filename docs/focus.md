# Small Qwen rerankers and synopsis evidence

M2 · C5 and C10–C13 · 2026-12-14. Follow-up to the [ranking diagnosis](rank-diagnosis.md). Test whether a newer backbone, extra evidence, top weighting and agreement across candidate orders make the scorer more responsive to the request. All weights, inputs, excerpts, predictions and adapters stay local. No serving changes.

## Design

Use [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and the text decoder of [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). Run both in BF16 with Transformers 5.5.4, fixed seed 42, no thinking output or generation. Hash-check the official checkpoints and load safetensors offline with remote code disabled.

- **Training** uses 64 randomly selected single-reference requests from the audited teacher export and 32 same-list pairs of opposite genre requests. The latter supply 64 requests with 16 cross-group preferences each. Each list has eight distinct families. Hold out every single-reference benchmark seed family and all candidate and tail families from the 119-query evaluation. No training title family occurs in either evaluation. The disjoint split and changed training mix preclude attributing a difference against earlier experiments to the loss alone.
- **Evidence** uses titles and at most five genres, optionally adding up to the first 24 whitespace-separated words of each available synopsis, including the reference if present. Missing plots use the short card. Training covers 980 of 1,024 candidate slots and all 64 seed descriptions. Similarity evaluation covers 950 of 952 slots and all 119 seeds. Excerpts may omit the decisive detail. This compares evidence at inference on the same model, with reference and candidate excerpts added together.
- **Listwise scoring** projects onto A–H logits. Merge forward and reverse rankings by rank sum. The control fits the plain pairwise softplus loss. The experimental loss doubles the weight of preferences from the most frequently preferred candidate(s) in each list and adds 0.1 times the mean squared difference between centered logits after aligning reversed slots. On genre pairs every positive wins equally, so the weighting cancels. These changes are evaluated jointly.
- **Pointwise scoring** ranks each candidate by the Yes minus No logit from its own prompt. The tuned version uses the same top-weighted loss. A candidate never sees its neighbors. Reversing the stored scores for the common evaluator is deterministic and cannot measure positional robustness, so these rows have no order tau. This approach requires eight candidate prompts per query.
- **Adapters** use rank-eight LoRA, alpha 16, on the MLP down projections of the last four blocks of both architectures. Optimize with AdamW at 0.0002 and clip gradients at 1. Each step uses two requests, keeping opposing requests in the same batch. Each request appears once per epoch for two epochs, once with excerpts and once without. The listwise models see both orientations each time. Reload each checkpoint in a new process.
- **Evaluation** uses both the previous 119 development queries with observed-vote nDCG@10 and 48 new eight-title lists with 96 requests. On each new list, four candidates have genre A without B and four have B without A. Swap the requested and excluded genres. The held-out tests use different genre combinations and different phrasing from training. The score averages the 16 pair decisions in each direction, then over lists. A fixed ranking gets 50%. Also count lists whose winners satisfy both opposing requests. This is an explicit tag test, separate from similarity or human preference.
- **Blending** ranks by twice the original hybrid rank plus the mean student rank. Preserve preview slots and leave positions nine and ten unchanged. Use the [previous scoring protocol](student-experiments.md) for agreement with 117 stable teacher judgments. Confidence intervals resample requests for similarity and entire opposing lists for genres. These are exploratory, single-seed comparisons with multiple variants.

## Reproduce

Use the [original environment](llm-student.md), .tsugimi/teacher-export-v6, .tsugimi/arms-v1/teacher and the same catalog and ratings files as the [prior experiments](student-experiments.md). Use uv with network access for setup only. The new environment supplies Transformers and its pinned dependencies on the module path above the existing Python 3.12 and CUDA torch installation. Recreate the original setup before this step if it is missing.

```sh
scripts/focus setup
scripts/focus smoke
d=.tsugimi/focus-v2
.venv/bin/python -m evals.retrieval.focus_data "$d"
for name in q3 q35; do
    scripts/focus "$d" "$name" train
    scripts/focus "$d" "$name" control
    scripts/focus "$d" "$name" predict
    scripts/focus "$d" "$name" point
    scripts/focus "$d" "$name" pointfit train
    scripts/focus "$d" "$name" pointfit predict
    scripts/focus "$d" "$name" aspects
done
.venv/bin/python -m evals.retrieval.focus_score "$d" q3 q35 > "$d/results.json"
```

Use a new output directory for each run. Predictions require matching manifests and checkpoint hashes. Preserve partial outputs separately if interrupted. The exploratory aspect test uses eight manually chosen requests after viewing the Attack on Titan list. It probes story details on a fixed slate. It is unsuitable for selecting a production model.

The older adapter can also be scored with excerpts using its original environment.

```sh
.venv/bin/python -m evals.retrieval.old_plots "$d"
old=.tsugimi/paired-v1
scripts/student predict "$old/teacher" "$old/run-teacher" --request "$d/prior.jsonl" --output "$d/prior.json"
.venv/bin/python -m evals.retrieval.old_plots "$d" --score
```

## Local results · 2026-12-14

The RTX 5060 Laptop GPU ran the 596,049,920-parameter Qwen3 and 752,393,024-parameter Qwen3.5 text models. Each adapter trained 131,072 or 147,456 parameters respectively. All six were reloaded. The new model used the native PyTorch fallback for gated linear attention. A second build of the data and manifest matched byte for byte.

The paired columns show **short cards / synopsis excerpts**. Similarity and blended similarity use nDCG@10. Genre accuracy averages preference decisions on the opposing lists. The last column counts lists where the first choice satisfied both requests in their respective runs. Hybrid alone scored .3137 on similarity.

| Model | Scoring and training | Similarity | Blended similarity | Genre accuracy | Both correct out of 48 |
|---|---|---:|---:|---:|---:|
| Qwen3 | Listwise, untuned | 0.2987 / 0.2983 | 0.3181 / 0.3151 | 55.7% / 50.2% | 1 / 0 |
| Qwen3 | Listwise, plain loss | 0.2781 / 0.2686 | 0.3077 / 0.3068 | 67.6% / 54.3% | 20 / 6 |
| Qwen3 | Listwise, weighted + consistency | 0.2754 / 0.2692 | 0.3071 / 0.3060 | 66.7% / 54.4% | 21 / 3 |
| Qwen3 | Pointwise, untuned | 0.2965 / 0.2930 | 0.3029 / 0.3122 | 98.7% / 96.2% | 48 / 47 |
| Qwen3 | Pointwise, weighted | 0.2942 / 0.2989 | 0.3098 / 0.3106 | 99.0% / 96.7% | 48 / 48 |
| Qwen3.5 | Listwise, untuned | 0.3009 / 0.2982 | 0.3175 / 0.3143 | 76.2% / 52.1% | 33 / 7 |
| Qwen3.5 | Listwise, plain loss | 0.2924 / 0.2752 | 0.3169 / 0.3083 | 95.4% / 70.1% | 47 / 23 |
| Qwen3.5 | Listwise, weighted + consistency | 0.2955 / 0.2867 | 0.3152 / 0.3093 | 95.6% / 68.0% | 48 / 28 |
| Qwen3.5 | Pointwise, untuned | 0.2833 / 0.2741 | 0.3043 / 0.3052 | 100.0% / 96.9% | 48 / 48 |
| Qwen3.5 | Pointwise, weighted | 0.2841 / 0.2799 | 0.3097 / 0.3081 | 99.9% / 98.2% | 48 / 48 |

### Interpretation

- With short cards, Qwen3.5 beat Qwen3 under the combined loss by .0201 nDCG [+.0044, +.0360] and 28.84 percentage points on the genre test. Qwen3.5 still trailed hybrid by .0183 [−.0357, −.0010]. Its change against its own plain-loss control was +.0031 [−.0075, +.0138]. Mean order tau for the combined loss was .034 with short cards and −.124 with excerpts. The new objective did not resolve order sensitivity.
- Adding excerpts to the combined-loss Qwen3.5 reduced genre accuracy by 27.54 percentage points [−30.86, −24.09]. Its similarity change of −.0088 [−.0252, +.0074] was inconclusive. On the previous best paired-v1 teacher adapter the same evidence change moved nDCG from .3063 to .2969. The original adapter never trained on plots. The current design cannot disentangle prompt length, excerpt quality or reference and candidate text.
- The strongest blended result was .3181 for untuned Qwen3 with short cards, a change of +.0044 [−.0035, +.0125] against hybrid. No promotion. Explicit constraints are already machine-checkable from metadata. A near-perfect score on this constructed test gives little information about story similarity.
- On eight hand-authored Attack on Titan requests, Qwen3 reached 2/8 intended first titles in all four tuned conditions. Qwen3.5 listwise reached 4/8 with short cards and 0/8 with excerpts. With excerpts it picked Deadman Wonderland five times and Gachiakuta three times. Pointwise Qwen3.5 reached 4/8 with either evidence format. This small test was designed after inspecting the list and does not represent a blind sample.

Keep hybrid and explicit metadata filters. Test query-specific plot sentences on fresh lists with independent preferences for different story elements. Match prompt length with an unrelated-text control and vary reference and candidate evidence separately. Require improvements on story preferences before expanding training.

## Recall alongside nDCG · 2026-12-14

For each request, count distinct relevant franchises retrieved in the first K results and divide by all distinct relevant franchises for that request, including those outside the candidate pool. Average these fractions equally over the 119 development requests. A relevant franchise needs at least one mapped title with three or more recorded suggestions in the pinned 2022 graph. Each counts once regardless of vote strength. Recall@1 differs from top-one hit rate. Unobserved titles may still be relevant.

| Ranking with short cards | Recall@1 | Recall@3 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Hybrid | 4.04% | 11.03% | 14.73% | 24.98% | .3137 |
| GPT-6.3 Astra | 7.15% | 14.45% | 19.03% | 24.98% | .3657 |
| Qwen3.5 listwise untuned | 3.66% | 9.94% | 15.43% | 24.98% | .3009 |
| Qwen3.5 listwise weighted + consistency | 3.28% | 9.36% | 14.21% | 24.98% | .2955 |

The tuned change in Recall@5 was −1.22 percentage points with a paired 95% interval [−2.84, +0.35]. All methods retained the same candidates through rank eight and fixed positions nine and ten. Every per-query Recall@8 and Recall@10 matched across the 20 model conditions, blends and both baselines. Use early recall for reranking and deeper recall for retrieval. Hybrid Recall@8 was 21.46%, @20 was 36.63%, @50 was 54.76% and @100 was 69.04%.

Reproduce from the original artifacts without GPU inference. The focus report includes per-query arrays and means for standalone and blended runs. The ceiling report replays the longer retrieval lists.

```sh
.venv/bin/python -m evals.retrieval.focus_score .tsugimi/focus-v2 q3 q35
.venv/bin/python -m evals.retrieval.ceiling .tsugimi/research.sqlite .tsugimi/fit-v2 .tsugimi/community.jsonl .tsugimi/colikes.npz
```

## Reranking 100 candidates

M2 · C5 and C10–C13 · 2026-12-14. Measure how freely replacing the top ten affects both retrieval coverage and ordering. Offline only. Use the frozen hybrid top 100 from fit-v2 for each of the same 119 single-reference development queries. Reject duplicate franchises, seed leakage or changes to the original top ten. Every slot is movable, including upcoming titles. Production preview rules stay unchanged.

Use the Qwen3.5-0.8B pointwise checkpoint from focus-v2. Its independent Yes minus No score allows comparison across batches. The earlier listwise checkpoint has eight output letters. Neither the listwise model nor the teacher has been evaluated on all 100. Score all 11,900 pairs for each evidence condition. Sort descending, breaking ties by hybrid order. A secondary comparison sorts by twice the hybrid rank plus the model rank, lower first. Only then take ten. Excerpts were available for 11,772 candidate slots and all references.

### Which data did the checkpoint see?

| Set | Distinct queries | Role |
|---|---:|---|
| Audited teacher pool | 10,819 | 898 single-title, 3,012 two-title, 2,943 three-title and 3,966 genre requests |
| Actual adapter training | 128 | 64 single-title requests from that pool plus 64 generated genre contrasts |
| Similarity development | 119 | Distinct reference franchises, repeatedly used to compare experiments |
| Genre test | 96 | Two opposing requests on each of 48 lists, separate from similarity scoring |

There is no percentage split of the full pool in this experiment. Its 86,552 presentations are eight orderings of each teacher query. The adapter saw 1,024 query-candidate slots per epoch over two epochs. Genre contrasts are additional synthetic examples. The 10,000-case smoke benchmark serves a separate purpose. Reserve a fresh similarity test set before choosing a larger model or training recipe.

The original exclusion of all benchmark seed families and all top-ten candidate families left only 108 eligible single-title teacher queries. Extending candidate exclusion to all 100 would leave three. No training franchise appears as a development reference or original top-ten candidate. At depth 100, every query includes at least one franchise encountered in training, totaling 867 of 11,900 slots. This is a test of unseen reference franchises with a partially familiar catalog. For scale, report unseen-reference and completely unseen-candidate performance separately.

### Reproduce the comparison

Use the environment and pointwise training commands above, the frozen fit-v2 rankings and the verified community snapshot. Start with a fresh directory. Raw scores and text stay local.

```sh
d=.tsugimi/deep-v1
.venv/bin/python -m evals.retrieval.deep_rerank "$d"
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTHONPATH="$PWD/.cache/q35-env/lib/python3.12/site-packages" \
  .cache/student-env/bin/python -m training.deep_rerank "$d"
.venv/bin/python -m evals.retrieval.deep_rerank "$d" --score > "$d/report.json"
```

Apply the three-recommender threshold and count each franchise once. Recall divides by all supported franchises for the reference, including those outside the 100. nDCG uses the strongest log2(1 + votes) gain per family and the global ideal top ten. Average queries equally. Missing community suggestions earn zero gain and can include valid recommendations. Intervals use 10,000 paired query resamples. Lost and added counts compare supported top-ten entries with hybrid across all requests.

### Pilot measurements

| Order over the same 100 | nDCG@10 | Recall@10 | Mean replacements | Lost | Added |
|---|---:|---:|---:|---:|---:|
| Hybrid | .3137 | 24.98% | 0 | 0 | 0 |
| Qwen3.5 pointwise, title and genres | .1014 | 9.29% | 8.78 | 257 | 79 |
| Hybrid and pointwise rank blend | .2469 | 21.22% | 4.28 | 116 | 67 |

Recall@100 stayed at 69.04%. The standalone change was −.2124 nDCG (95% interval −.2515 to −.1728) and −15.69 percentage points of recall (−19.16 to −12.40). Of 1,190 top-ten slots, 77 included training families after standalone reranking and 34 after blending. For Attack on Titan, the count of supported results fell from eight to four. The model promoted Dr. Stone from 99 to three. The community snapshot has incomplete coverage, especially for recent shows.

Keep hybrid in serving. The synopsis pass was stopped at the owner's request. No synopsis result is reported for the 100-candidate test. The earlier pilot adapter had seen both evidence styles during training.

### Full teacher pool

Run the short-card experiment from the same base checkpoint. Prepare one eight-candidate list per teacher query. Both epochs use only the query, title and genres. The original pointwise trainer ignores empty evidence fields. Two requests per step give 5,410 steps per epoch, including the last singleton. The run excludes all 1,997 single-title benchmark reference families from training in every role. The 119 development seed families remain unseen. Candidate families may recur, including 680 of the original 1,190 top-ten slots and 7,011 of 11,900 overall. The change in training mix, candidate overlap and evidence means any difference from the pilot cannot be attributed solely to sample size.

```sh
data=.tsugimi/scale-point-v1
out=.tsugimi/deep-scale-v1
.venv/bin/python -m evals.retrieval.scale_point "$data"
.venv/bin/python -m evals.retrieval.deep_rerank "$out"
scripts/scale-point "$data" "$out" > "$data/train.log" 2>&1
```

Read progress from train.log and the final comparison from report.json in the evaluation directory. The runner reuses a completed checkpoint for scoring. Interrupted training before checkpoint creation restarts from the base weights. Keep the private directories out of Git.

### Full-pool results · 2026-12-15

Both epochs completed on 10,819 distinct queries with 281,658 teacher preferences. Training loss averaged .4656 then .4028. Training took 5,093 active seconds and inference took 208 seconds on the laptop GPU. The fresh process loaded the adapter and evaluated 11,900 title and genre prompts on the same byte-identical input file as the pilot. The saved report reproduced byte for byte.

| Order | nDCG@10 | Recall@10 | Mean replacements | Lost | Added |
|---|---:|---:|---:|---:|---:|
| Hybrid | .3137 | 24.98% | 0 | 0 | 0 |
| Pointwise, 128 training queries | .1014 | 9.29% | 8.78 | 257 | 79 |
| Pointwise, 10,819 training queries | .1522 | 13.01% | 8.72 | 241 | 105 |
| Hybrid and full-pool rank blend | .2967 | 24.01% | 4.03 | 91 | 86 |

Across the 119 development queries, full-pool pointwise scoring improved over the pilot by .0508 nDCG (paired 95% interval .0222 to .0799) and 3.71 recall percentage points (1.24 to 6.15). Relative to hybrid it lost .1616 nDCG (−.2063 to −.1183) and 11.98 recall points (−15.74 to −8.34). Blending reduced the gap. Its paired intervals against hybrid include zero on both metrics. Keep hybrid as the default.

All methods retained 69.04% Recall@100. The full model displaced most of the top ten despite better average scores. Only 898 training queries have one reference and every training list has eight candidates. Next test teacher preferences on single-reference lists sampled across the full retrieval depth, including hard negatives. Compare a model that uses hybrid rank as an input against the fixed blend on a fresh split. The current comparison cannot isolate the effect of scale from training mix or candidate familiarity.
