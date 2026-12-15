# Listwise distillation with Qwen3.5

M2 · C5 and C10–C13 · 2026-12-15. Measure whether training on complete rankings and comparing titles jointly improves the [full-pool pointwise experiment](focus.md#full-pool-results--2026-12-15). The offline comparison keeps the title and genre evidence, frozen retrieval, 119 development queries, training identities, base model and adapter architecture. Serving stays unchanged. Synopsis experiments remain paused.

## What the student learns

Recover the two original eight-title orders per query from distill-scale and teacher-queue-v1. Verify archive hashes against teacher-export-v6, invert each presentation order, and check that both ballots reproduce the preferences previously exported. Keep both complete permutations, including positions where the judges disagree. Only query, cards and the two permutations go into the training file. There are 21,638 rankings over 10,819 queries. Of those queries 898 have one reference, 5,955 have multiple references and 3,966 have genre constraints.

The trainer shuffles the eight choices and relabels both rankings each time. The model sees all eight choices together. Its last prompt state yields eight letter logits. ListMLE models selection without replacement. At each rank the loss adds the log-sum-exp of scores still in contention minus the score of the teacher's next choice. Sum over positions and average over both teachers and all requests in the batch. Uniform logits give log(8!) or 10.605. This is a likelihood over full permutations using one vector of utilities. It does not generate the letters autoregressively.

Train the same four MLP projections with rank-eight LoRA, alpha 16, seed 42, BF16 backbone, AdamW at 0.0002 and gradient clipping at 1. Use batches of eight lists and two epochs. The pointwise trainer used batches of two requests. The comparison changes the prompt, objective, use of disputed preferences, update count and inference procedure together. It cannot establish that pairwise loss alone caused a deficit.

## From eight choices to 100

For each query, deterministically shuffle 100 candidate indices and construct 100 overlapping groups of eight using cyclic offsets. Each title occupies each letter exactly once. Consecutive offsets connect the groups. Subtract each group's mean logit and average each title's eight centered scores. This cancels additive group and letter biases. Competitors still influence the result. Each query costs 100 model prompts and each candidate has at most 56 distinct opponents. Only the model inputs for the eight-title group enter each forward pass.

Sort all 100 candidates by aggregate score with hybrid order breaking ties. Compare with the original hybrid and the pointwise checkpoint. Also test the same fixed two-to-one hybrid/model rank blend. Check identical candidate membership and no seed-family leaks, then compute community nDCG@10 and Recall@10 with [the same denominators](focus.md#reranking-100-candidates). Bootstrap paired query deltas against hybrid and the standalone pointwise model. Repeated use of these development queries limits generalization. No independent human test is available.

## Reproduce

Use the offline CUDA environment from scripts/focus setup and the private data used for [full-pool training](focus.md#full-teacher-pool). Keep the original ballot archives, teacher-export-v6, scale-point-v1 and deep-scale-v1 in .tsugimi. Run from the repository root with a fresh directory.

```sh
scripts/list-mle .tsugimi/list-mle-v1
.venv/bin/python -m evals.retrieval.list_score .tsugimi/list-mle-v1
```

The first command prepares targets, tests the objective, trains, reloads the final adapter in a separate process, predicts and writes report.json. The second replays scoring without the GPU. Use a fresh directory after interrupted training. A completed recipe skips training and saved predictions skip inference. Avoid concurrent runs on the same directory. Adapters, ballots, raw predictions and prompts stay local.

## Other listwise models

| Option | Why consider it | Local experiment and constraints |
|---|---|---|
| [LightOn-rerank-LW-0.8B](https://huggingface.co/lightonai/LightOn-rerank-LW-0.8B) | Apache-2.0, Qwen3.5 backbone with prior listwise training. Generates an ordered sequence of four identifiers. | Closest direct sequence baseline. Evaluate the published four-item sliding windows first. Fine-tune on shuffled four-item subsets, preserving relative teacher order. Measure order sensitivity and latency over 49 sequential windows per query. |
| [E2Rank-0.6B](https://huggingface.co/Alibaba-NLP/E2Rank-0.6B) | Apache-2.0 with [second-stage training scripts](https://github.com/Alibaba-NLP/E2Rank#training). A list conditions the query embedding. Candidate embeddings can be cached. | Try the documented 20-item context and score all 100 by cosine similarity. Test query-side LoRA on eight-item lists with frozen candidate vectors. Refresh the cache if the document encoder changes. |
| [LiT5-Distill-base-v2](https://huggingface.co/castorini/LiT5-Distill-base-v2) | The [authors](https://github.com/castorini/LiT5) support ordering up to 100 passages jointly. | Attractive for full-list generation. Check checkpoint licensing first. The Hugging Face page lacks a model card. |
| [Jina reranker v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) | 0.6B joint list scoring with a projection head. | CC BY-NC 4.0. Keep commercial licensing and custom-code review in scope before adoption. |

These alternatives have no Tsugimi measurements yet. Check peak memory with a single local update and verify checkpoint reload before a full run on 8 GB. Compare zero-shot and tuned performance on the same held-out requests with query latency, valid permutation rate, order stability and overlap audits.
