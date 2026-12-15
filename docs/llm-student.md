# Fine-tune a language model for anime ranking

M2 · C5, C10–C13. The student is [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). GPT-6.3 Astra supplies preferences through independent Codex agents. This pipeline trains attention adapters directly inside the language model. The earlier [linear rankers](distillation.md) remain experiment baselines. Production serving is unchanged.

## Environment

Run all commands from the project root on Linux x86-64. Use a CUDA 13 compatible driver and an accessible NVIDIA GPU supporting BF16 for the real run. Check `nvidia-smi` in the environment where training will execute. The student uses a separate Python 3.12.16 environment to avoid adding CUDA or PyTorch to the application. Allow disk space for several gigabytes of packages, cached wheels, the 1.5 GB checkpoint and private experiment artifacts.

```sh
export PATH="$PWD/.tools:$PATH"
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/py"
uv sync --locked --extra semantic
scripts/student setup
scripts/student verify
```

Only setup needs network access for the software and base weights. Run it with uv online. It installs the two hashed dependency lists in order, with PyTorch 2.10.0 from the CUDA 13.0 wheel index and Transformers 4.57.6 from PyPI. The latter pins the shared filelock package last. The [fetcher](../training/assets.py) verifies each model file, supports resuming partial downloads and refuses altered files. The [smoke test](../training/smoke.py) trains an adapter on a tiny random CPU model and verifies that restoration reproduces predictions. Subsequent steps use offline model loading with remote code disabled.

To regenerate dependency hashes intentionally, use the same Python interpreter and uv version as the original environment (uv 0.13.15).

```sh
uv pip compile --python .cache/student-env/bin/python --index-url https://download.pytorch.org/whl/cu130 --no-header --generate-hashes training/torch.in -o training/torch.txt
uv pip compile --python .cache/student-env/bin/python --no-header --generate-hashes training/transformers.in -o training/transformers.txt
```

## Inputs and label separation

Prepare the local [research catalog](mal-bulk.md), [vectors](semantic-evaluation.md), [benchmark](benchmark-generation.md), [2022 recommendation snapshot](feedback-sources.md) and frozen hybrid candidates in [fit-v2](learned-ranking.md#reproduce-locally). Only the hybrid rankings are read from fit-v2. Use fresh directories for every new experiment. To reproduce with existing teacher files skip the first command below.

```sh
teacher=.tsugimi/distill-v1
data=.tsugimi/lm-v2
run=.tsugimi/qwen3-letter-v2
scripts/student teacher "$teacher"
```

Use the exact two independent GPT-6.3 Astra Codex agent assignments in [the teacher procedure](distillation.md#procedure) on the teacher directory. Each side reads its own JSONL file and writes a JSON object with one permutation or abstention per query. Do not send private catalogs, votes, query logs or credentials. Keep the two label files for reproduction. A fresh teacher run can yield different orders. The repository includes code for the pipeline and tests. Private labels, external data, weights and adapters stay in ignored storage.

```sh
scripts/student prepare "$data" --teacher "$teacher" --rankings .tsugimi/fit-v2/rankings.jsonl
```

The [preparation code](../evals/retrieval/lm_student.py) validates the teacher's candidate mapping and blocks all benchmark reference families on both sides of training. It accepts only lists with at least 21 of 28 preferences in common and two shared top-three entries. A training row has a query, eight title and genre cards, and zero-based preferred/less-preferred index pairs. Four deterministic shuffles remap the same pairs. They increase exposure to different positions without creating independent observations.

For teacher agreement evaluation, repeat the two assignments with **fresh** agents in the data directory. The left and right files there contain a fixed sample of 24 evaluation requests. Keep these JSON answers separate from the teacher directory. Neither the trainer nor the prediction stage reads these judgments. Omitting both disables the teacher comparison. The community comparison still runs.

## Training, reload and scoring

```sh
scripts/student run "$data" "$run" letter
scripts/student run "$data" .tsugimi/qwen3-relevance-v2 relevance
scripts/student query "$data" "$run" 'i want some animes like attack on titan'
```

The equivalent steps for debugging the letter model follow. Add `--readout relevance` to the train step to train the other variant. Prediction reads the saved choice. Choose a fresh run directory for training. After interruption at prediction or scoring, restart from that step. Existing checkpoint and prediction paths are protected. A partially trained epoch cannot be resumed.

```sh
scripts/student train "$data" "$run"
scripts/student predict "$data" "$run"
scripts/student score "$data" "$run"
```

The [trainer](../training/student.py) feeds the complete list to a causal LLM. In letter mode it projects the last prompt state onto the original vocabulary rows for A through H. In relevance mode the prompt lists all choices first, then repeats each title with a relevance question. The score at each question is the next-token logit for Yes minus that for No. Earlier questions contain no teacher responses. Both variants share the same language model and train separate adapters.

Optimize mean softplus of the less-preferred logit minus the preferred logit over agreed pairs. The base weights remain frozen in BF16. Rank-eight LoRA matrices in the last twelve layers' query and value projections train in FP32 with alpha 16. Use AdamW at 0.0002, gradient clipping at 1, batch size four, four epochs and seed 42. CUDA arithmetic may vary across devices.

The checkpoint consists of adapter.safetensors and run.json with hashes, model revision, training configuration, losses, GPU, software versions and peak allocated memory. Prediction launches in a fresh process, scores the original model, verifies and reloads the saved adapter, then reruns the same prompts. It writes predictions.json. Restore using the same source revision and input hashes. The combined run also saves metrics.json. The [query command](../evals/retrieval/lm_query.py) accepts a fresh request and reranks eight distinct hybrid candidates. It leaves upcoming titles in their original slots.

## Interpretation

Compare hybrid, untouched Qwen and LoRA on identical candidate lists. Present the first eight results twice in opposite orders, combine by rank sum with original order breaking ties, restore preview slots, and retain positions nine and ten for observed-vote nDCG@10. Report mean between-order Kendall tau and paired 95% bootstrap intervals over requests. Estimate teacher pair accuracy as a macro average over stable evaluation requests. Always report coverage. Keep the teacher metric separate from historical votes and human judgments. Reject promotion on training loss alone. Inspect regressions and require independent human evaluation before a serving change.

## Local pilot · 2026-12-14

Each adapter trained 491,520 parameters on the RTX 5060 Laptop GPU with PyTorch 2.10.0+cu130 and Transformers 4.57.6. The 24 training requests supplied 624 distinct agreed comparisons and 96 shuffled examples. The evaluation contained 119 different seed families. Two fresh Astra agents ranked a fixed 24-request subset. Of those, 23 requests with 594 agreed pairs passed the stability rule. Their scores are model agreement, not human labels.

| Model | Observed-vote nDCG@10 | Teacher pair accuracy | Order tau |
|---|---:|---:|---:|
| Hybrid | 0.3137 | 59.35% | n/a |
| Base, letter | 0.2989 | 49.94% | 0.658 |
| LoRA, letter | 0.2912 | 54.25% | −0.444 |
| Base, relevance | 0.3000 | 52.04% | 0.332 |
| LoRA, relevance | 0.2962 | 51.91% | −0.004 |

The final letter training process took 18.1 seconds and peaked at 2.06 GiB allocated. Relevance took 23.9 seconds and peaked at 2.42 GiB. These numbers exclude setup and evaluation. An earlier letter run at 1714d1c scored 0.2860. Exact ranks vary across GPU runs. The second variant was tried after inspecting the first results, so these are development measurements.

Both checkpoint reloads succeeded. Neither adaptation improved measured vote recovery over its own base. The paired 95% intervals for the change from the respective untuned models were [−0.0326, +0.0177] and [−0.0226, +0.0154]. Order sensitivity increased after tuning. Keep both experimental. Before a larger run, expand the number of distinct training requests, test order-consistency training and use a new independent evaluation set.

The subsequent [teacher and community audit](teacher-audit.md) measures GPT‑6.3 on the same 119 requests and tests for learned position bias by rotating the training slots.

For the larger training set, use the [expanded pool procedure](training-pool.md) after preparing the frozen evaluation inputs. It adds independent training requests, preserves label provenance and balances every candidate position.

See the [small Qwen comparison](focus.md) for Qwen3.5, synopsis inputs, opposing requests, top-weighted training, order consistency and independent candidate scoring.
