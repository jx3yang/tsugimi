# Local LLM theme selection

C10 · Optional offline experiment. Select three central themes for a reference work from its normalized genres and tags. This creates soft ranking inputs. Keep source facts, content filters and human judgments separate.

## Reproduce

Use the [private research catalog](mal-bulk.md#build-the-local-research-index). The fetch script requests two public assets totaling about 519 MB from the [pinned ONNX conversion](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) of [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). It verifies SHA-256 before installation. Use only trusted assets. Inference uses two local CPU threads with no API requests. Set up the semantic extra first.

```sh
uv sync --locked --extra semantic
.venv/bin/python scripts/fetch_qwen.py
.venv/bin/python -m tsugimi.enrich .tsugimi/research.sqlite .tsugimi/enriched-v2.jsonl --model .cache/qwen --ids 32996 3070 309174 40 42 538 18506 2 307036
```

Use internal work IDs. Run one writer on a stable SQLite snapshot. The experiment targets small seed lists. Each new row atomically replaces the checkpoint with all validated rows. A repeated invocation skips completed IDs. Unknown IDs, model failures or corrupted checkpoints stop the run. Preserve the old file and use a new filename when upgrading the catalog or recipe. Keep the file local and ignored by Git.

## Method and limits

The scorer serializes the first 850 characters of each synopsis, escaping role markers. It selects up to 26 supported labels alphabetically from the parser vocabulary, excluding award and demographic fields. A missing synopsis or fewer than four candidates produces an insufficient-evidence count. Each model call scores the first token of each space-prefixed lowercase label. The pinned tokenizer must give each candidate a distinct initial token. This approximation ignores later tokens. Repeat with reversed choices and add the logits for each label. Take the top three, breaking ties by label. The 512-token ceiling bounds CPU memory. Context overflow stops the run. This model can misread a plot, overfit option position or follow embedded instructions. No arbitrary model text enters the catalog.

Use `tsugimi.enrich.load(path, database)` with pathlib paths. It returns a mapping from work ID to an ordered tuple of three distinct labels. The loader validates exact serialized rows against the database digest, evidence, prompt hashes, recipe, pinned model revision, selected-label checksum and unreviewed state. Digests detect changes but cannot authenticate a writer. The score has no calibrated probability interpretation. Use only for an opt-in comparison against the existing ranker. Check relevance independently with blind review.
