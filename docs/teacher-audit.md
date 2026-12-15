# Teacher and community audit · 2026-12-14

The two [language model students](llm-student.md) and GPT-6.3 Astra rank the same first eight candidates, leaving hybrid positions nine and ten fixed. Reuse the original 24 development requests and collect the remaining 95 from fresh Codex agents under the same blinded brief. Merge two reversed orders by rank sum, break ties with hybrid order and preserve preview positions. No additional evaluation responses enter training. This measures reranking with title and genre evidence on older, well-covered anime.

## Reproduce

Use the student runbook's .tsugimi/lm-v2 inputs with both original teacher answer files, the two saved prediction runs named qwen3-letter-v2 and qwen3-relevance-v2, and the pinned [2022](feedback-sources.md) and [2025](suggestions.md) snapshots. Create a fresh teacher-audit directory using the first command.

```sh
.venv/bin/python -m evals.retrieval.teacher_audit --prepare
```

Give each of two fresh GPT-6.3 Astra Codex agents the [same teacher brief](distillation.md#procedure). Assign one side per agent, batching files numbered 0 through 3. Each reads only its assigned .tsugimi/teacher-audit/SIDE0.jsonl through SIDE3.jsonl and writes the matching .json objects. Save the private report outside version control.

```sh
.venv/bin/python -m evals.retrieval.teacher_audit > .tsugimi/teacher-audit/metrics.json
.venv/bin/python -m evals.retrieval.position_probe .tsugimi/lm-v2 .tsugimi/lm-rotate
scripts/student run .tsugimi/lm-rotate .tsugimi/qwen3-rotate letter
```

## Coverage and sensitivity

All three file hashes matched the pinned sources. The ratings ZIP contained 7,813,737 rows, including 1,476,496 unrated views. Its 6,337,241 explicit scores do not supply the direct recommendation counts used by this metric. After local mapping and cross-family filtering the two suggestion tables contain 45,744 and 57,796 directed pairs respectively. They share 44,418 directed pairs, so the second is a sensitivity check with overlapping evidence.

Only 119 of 2,500 single-reference requests have five or more other families with at least three recorded recommendations each. Among their 1,190 result slots, 298 have that level of support, 502 have any 2022 support and 552 have 2025 membership. Thirteen requests have no measured positive in their top ten. Unobserved suggestions earn zero gain without establishing irrelevance.

| Method | 2022 votes ≥3 | All 2022 counts | 2025 membership |
|---|---:|---:|---:|
| Hybrid | .3137 | .3845 | .5022 |
| GPT-6.3 Astra | .3657 | .4274 | .5442 |
| Letter LoRA | .2912 | .3579 | .4757 |
| Relevance LoRA | .2962 | .3629 | .4837 |
| Best attainable with this shortlist | .4232 | .4674 | .5821 |

Compare nDCG@10 **within each column**. The last row uses the known gains to sort the eight moveable slots subject to preview constraints. The denominator still includes all known families. The 2022 teacher improvement over hybrid was +.0520 with a paired 95% bootstrap interval of +.0358 to +.0693 across 119 requests. It won 68, lost 24 and tied 27. All requests had complete ballots. The stability filter retained 117. Average teacher order tau was .852. The teacher beat hybrid even when including unstable requests.

## Position diagnostic

The base letter model selected A first in all 238 presentations. The tuned model selected C first 167 times and D 69 times. C and D won 55.6% and 55.2% of training comparisons involving their respective slots. The four randomized presentations of each of 24 requests did not equalize preference exposure. Rotate training cards and remap preference indices by four positions. This moves C and D to G and H while keeping every title preference, evaluation input and training hyperparameter fixed.

After retraining, G or H won 237 of 238 first choices (74 G, 163 H, one C). Observed-vote nDCG@10 was .2947. This strongly implicates presentation bias in the letter student. It does not quantify how much of the metric gap is due to this shortcut. The relevance variant has poor order agreement too, but this intervention only tested the letter variant. Test exactly balanced permutations per request and a larger set of independent training requests before changing the serving default. Human judgments are still outstanding.
