# Offline pointwise teacher pilot

C5 and C11 · Run this experiment separately from [human judgments](golden-dataset.md). Use synthetic requests and a private research catalog with the [pinned CPU model](enrich.md). Each input JSONL line has exactly four fields. Use internal catalog IDs. The following example is fictional.

```json
{"qid":"example","query":"shows like Glass Harbor","references":[2],"work_id":6}
```

```sh
.venv/bin/python -m evals.retrieval.teacher .tsugimi/research.sqlite .tsugimi/teacher-input.jsonl .tsugimi/teacher-v1.jsonl --model .cache/qwen
```

The judge sees the request, up to 540 characters of synopsis shared between one to three references, and up to 540 characters of candidate synopsis. Omit system rank, method names, prior reviews and aggregate behavior. The rubric assigns 0 for unrelated or disallowed results, 1 for broad overlap that misses a central feature, and 2 for a close match on distinctive themes, conflict and tone. Qwen selects among three single-token label words by their logits. Repeat with reversed option order. Disagreement, ties or missing text yield a null grade. The output records both votes, status, model identity and catalog, input and prompt hashes. A context overrun or invalid input stops the run before publishing. Choose a fresh path for each pilot.

For the initial Attack on Titan probe, use request s1 with reference 32996 and hybrid candidates 42392, 202696, 41698, 41658 and 203518. Include 20330 and 11360 as off-topic controls. Local Qwen 0.5B produced four agreements at grade 0 and three disagreements. The pilot failed to distinguish plausible matches from controls. Agreement alone cannot establish correctness. Keep these weak signals out of human relevance scores and training data. Compare with independently measured aggregate preference evidence after inference. Route disagreements to blinded human review. Recheck on new requests with an independent judge before considering any scoring use.
