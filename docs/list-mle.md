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
| [RankMistral100](https://huggingface.co/liuwenhan/RankMistral100) | MIT, Mistral-7B-Instruct-v0.3 trained on full 100-passage rankings. | Closest match for one prompt containing all 100. Check quantized inference and malformed outputs before budgeting long-context adapter training. Our eight-item labels cannot supply complete 100-item orders. |
| [RankZephyr 7B](https://huggingface.co/castorini/rank_zephyr_7b_v1_full) | MIT, listwise instruction tuning with [RankLLM](https://github.com/castorini/rank_llm) support. | Larger generative baseline. Compare [20-item windows with stride 10](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/zhou-2026-longranker.pdf#page=10) on hardware with sufficient memory. |
| [LightOn-rerank-LW-0.8B](https://huggingface.co/lightonai/LightOn-rerank-LW-0.8B) | Apache-2.0, Qwen3.5 backbone with prior listwise training. Generates an ordered sequence of four identifiers. | Closest direct sequence baseline. Evaluate the published four-item sliding windows first. Fine-tune on shuffled four-item subsets, preserving relative teacher order. Measure order sensitivity and latency over 49 sequential windows per query. |
| [E2Rank-0.6B](https://huggingface.co/Alibaba-NLP/E2Rank-0.6B) | Apache-2.0 with [second-stage training scripts](https://github.com/Alibaba-NLP/E2Rank#training). A list conditions the query embedding. Candidate embeddings can be cached. | Try the documented 20-item context and score all 100 by cosine similarity. Test query-side LoRA on eight-item lists with frozen candidate vectors. Refresh the cache if the document encoder changes. |
| [LiT5-Distill-base-v2](https://huggingface.co/castorini/LiT5-Distill-base-v2) | The [authors](https://github.com/castorini/LiT5) support ordering up to 100 passages jointly. | Attractive for full-list generation. Check checkpoint licensing first. The Hugging Face page lacks a model card. |
| [Jina reranker v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) | 0.6B joint list scoring with a projection head. | CC BY-NC 4.0. Keep commercial licensing and custom-code review in scope before adoption. |

Only LightOn among these alternatives has Tsugimi measurements below. Check peak memory with a single local update and verify checkpoint reload before a full run on 8 GB. Compare zero-shot and tuned performance on the same held-out requests with query latency, valid permutation rate, order stability and overlap audits.

## Generating the ranking with LightOn

Use the text decoder of [LightOn LW 0.8B](https://huggingface.co/lightonai/LightOn-rerank-LW-0.8B/tree/b6b897c646a9ea980692fb3278ffa04867919b8c) at the pinned Apache-2.0 revision. Keep the published text prompt format and render each title and its genres as JSON. Preflight both epochs with the release tokenizer. No synopsis, images or remote code.

Each epoch shuffles each eight-title list and divides it into two disjoint four-title groups. The first epoch uses the first teacher's full order restricted to each group. The second uses the second teacher with a fresh grouping. This produces 21,638 sequences per epoch with all 10,819 training requests represented. Every title appears once per epoch. Some comparisons across halves never occur.

Given the complete prompt, train by teacher forcing the sequence of identifiers. Only unchosen IDs can be generated. Sum of the three conditional negative log probabilities gives the sequence loss. The trainer averages over the three decisions and batch. Punctuation and the sole remaining fourth ID are deterministic. Unlike the single-vector ListMLE model, each next choice conditions on all earlier choices. Train rank-eight LoRA on the same four MLP projections, alpha 16, batch size 16, AdamW at 0.0001, gradient clipping at 1, seed 42. The smoke check sums the probabilities of all 24 paths and checks earlier IDs receive zero gradient at later steps.

Run both original and tuned weights with greedy constrained decoding. This differs from the publisher's free-form generation and regex fallback. Starting with the hybrid order, rank four at a time from positions 97–100 through 1–4, moving two positions up each step. Replay all 49 permutations per query. Only the window spanning ranks 9–12 crosses the top-ten boundary, so at least eight original top-ten results always survive. Compare tuned against base under the identical constraint. The unrestricted ListMLE experiment can replace all ten results.

### Reproduce LightOn

Use the same environment, saved training targets and top-100 inputs as above. The first command downloads and verifies the pinned model and tokenizer. The second uses offline local files.

```sh
.venv/bin/python -m training.light_assets --fetch
scripts/light-rank .tsugimi/light-v1 .tsugimi/list-mle-v1
.venv/bin/python -m evals.retrieval.light_score .tsugimi/light-v1 .tsugimi/list-mle-v1
```

The final command independently replays the saved window orders against the vote snapshot. Use a fresh output directory for a new experiment. The runner skips completed stages and training starts over if interrupted before recipe creation. Inspect base.json, recipe.json, tuned.json and report.json locally. Store no data or adapters in Git.

## Measured results · 2026-12-15

All runs used the same 119 development queries and original hybrid top 100. Each column averages queries equally. Replacements count titles entering the top ten from ranks 11–100.

| Method | nDCG@10 | Recall@10 | Mean replacements |
|---|---:|---:|---:|
| Hybrid | .3137 | 24.98% | 0 |
| Qwen3.5 pointwise | .1522 | 13.01% | 8.72 |
| Qwen3.5 ListMLE | .1527 | 13.32% | 8.28 |
| Hybrid and ListMLE rank blend | .2869 | 22.08% | 3.72 |
| LightOn LW released | .2866 | 25.07% | 1.21 |
| LightOn LW tuned | .2694 | 24.94% | 1.80 |

The ListMLE change versus pointwise was +.0006 nDCG (paired 95% interval −.0327 to +.0354) and +.31 recall percentage points (−2.58 to +3.26). Both comparisons are inconclusive. The ListMLE pass lost 222 supported top-ten entries and added 95 relative to hybrid.

LightOn tuning changed nDCG by −.0172 (−.0359 to +.0019) and recall by −.13 percentage points (−1.28 to +1.02) versus released weights. The intervals include zero. Both LightOn checkpoints ranked below hybrid on nDCG with paired intervals excluding zero. Released LightOn lost 23 supported entries and added 23. Tuned LightOn lost 39 and added 33. The top-ten membership constraint limits recall changes.

On the RTX 5060 Laptop, ListMLE training took 1,486 seconds and prediction took 491 seconds. Mean permutation loss fell from 10.207 to 10.082. LightOn training took 1,751 seconds and its mean loss per choice fell from .9522 to .9064. Released and tuned inference took 569 and 585 seconds respectively. These times cover whole batched runs and exclude checkpoint loading for inference. Both reports replayed byte for byte.

### Order sensitivity

In the original sliding windows, the released model picked slot three first 4,471 times out of 5,831. Earlier winners carry into later windows, so that count confounds position with candidate selection. As an exploratory control, rotate each query's original hybrid top four through all four positions without carrying winners forward. Each title appears once in each slot.

| Checkpoint | First choice counts by slot 1 / 2 / 3 / 4 | Same title won all four rotations |
|---|---|---:|
| Released | 106 / 164 / 97 / 109 | 47 of 119 |
| Tuned | 264 / 67 / 47 / 98 | 30 of 119 |

The apparent third-slot preference did not persist. The tuned model picked slot one in 55.5% of presentations and changed its winner on 89 of 119 queries. This measures order sensitivity on four-title lists. It cannot explain the entire nDCG gap. Keep hybrid in serving. Before further tuning, test balanced rotations on deeper single-reference teacher lists and reserve fresh evaluation queries.

Run once after the LightOn comparison. The diagnostic writes rotations.json exclusively.

```sh
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTHONPATH="$PWD/.cache/q35-env/lib/python3.12/site-packages" \
  .cache/student-env/bin/python -m training.light_rotation .tsugimi/light-v1 .tsugimi/deep-scale-v1/inputs.jsonl
```
