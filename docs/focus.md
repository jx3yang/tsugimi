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
