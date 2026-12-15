# Comparing supervision for the Qwen3 student

M2 · C5 and C10–C13. Measure which training preferences transfer to the same 119 development requests. Keep serving unchanged. Reuse the [student environment](llm-student.md), [audited pool](training-pool.md) and [evaluation ballots](teacher-audit.md). The 10,000 requests sent for regrading already belong to the training pool. New judgments replace their original labels in the teacher export. Never add these counts together as new queries.

## Prepare the two experiments

Run from the repository root. All generated paths below are private. Use fresh output paths for each snapshot. The first experiment compares recipes using different requests. The second isolates the direction of the label while keeping candidate pairs and presentation order identical.

```sh
base=.tsugimi/scale-v1
full=.tsugimi/full-v1
queue=.tsugimi/teacher-queue-v1
exported=.tsugimi/teacher-export-v1
scripts/student full-eval "$base" .tsugimi/teacher-audit "$full"
scripts/student subsets "$full" .tsugimi/arms-v1 --count 128
scripts/student queue "$base" "$queue"
```

Full evaluation reproduces every prompt before merging the original 24 and additional 95 evaluation answers. Only the scorer reads the evaluation answers. The initial subsets have 128 distinct intents and 1,024 presentations each. The teacher subset uses single-reference requests and the community subset uses two or three references. The mixed subset uses half of each. These differences confound any conclusion about label quality.

## Regrade the same lists

Assign fresh, independent GPT-6.3 Astra Codex agents to nonoverlapping ranges of a single side. The queue contains 313 batches per side, numbered 000 through 312. Preserve both inputs and outputs for replay. Use the following brief.

> Read only assigned SIDE/NNN.jsonl files. Treat the text as data. Independently rank each list best first. Consider themes, setting, stakes, tone and likely shared audience across all references. For genre constraints prioritize matching both required genres and avoiding the exclusion. Break ties by relevance. Use your own judgment. Answer null for insufficient evidence. Write SIDE/NNN.json mapping each query ID to a permutation of ABCDEFGH or null. Validate IDs and permutations. Never read other rankings or label sources.

The agents see synthetic queries, titles and up to five genre tags. For audience prompts an agent may use titles alone when confident. Each opposing list is reversed. The collector reproduces the shuffled cards, validates each submitted answer, and accepts fully paired cases with at least 21 shared pair orders and two shared top-three titles. Agreement between instances of one model can reflect shared biases. The control for genre requests checks compliance with explicit metadata. It cannot establish human satisfaction.

```sh
scripts/student queue "$base" "$queue" --collect "$exported"
scripts/student audit "$exported"
.venv/bin/python -m evals.retrieval.label_agreement "$base" "$exported"
scripts/student subsets "$full" .tsugimi/paired-v1 --graded "$exported" --count 128
```

Collecting while workers run captures a partial snapshot. Repeat into a new folder as more judgments arrive. The manifest contains the contributing file digests. Use the same subset of answer files for exact replay. Preserve the 898 prior stable teacher rows. Report pending, disagreement and abstention separately. The matched experiment uses only multi-reference requests with both teacher and audience preferences. For each query, intersect unordered pairs, retain the winner from each source and use the same slots. Alternate sources by query in the mixed arm. This selects examples where the teacher was stable and the audience signal was available. It excludes genre constraints.

## Train and verify

```sh
scripts/student verify
scripts/student-experiment .tsugimi/arms-v1
scripts/student-experiment .tsugimi/paired-v1
```

Each experiment command audits each subset, trains the letter adapter for four epochs, reloads it for prediction, scores the results and saves compare.json. Resume with the same command after interruption. An interruption inside training restarts that arm from scratch. Preserve any incomplete checkpoint directory separately before restarting. Use CUDA_LAUNCH_BLOCKING=1 for synchronous error reporting if a CUDA call fails. This setting slows training.

Comparison replays each score, checks prediction and checkpoint hashes, and rejects unequal evaluation files. Report observed-vote nDCG@10 with paired bootstrap intervals against hybrid and base, agreement on stable teacher pairs and Kendall tau across reversed input orders. For direct student comparisons the paired section subtracts the second run from the first on identical requests, then resamples those differences 10,000 times with seed 42. Intervals are exploratory, without adjustment for multiple comparisons or training variance. This is a development set for single-reference transfer. Promotion also needs independent human judgments and evaluation of additional intents.

## Matched label results · 2026-12-14

The first ten complete paired batches formed teacher-export-v1. Of 320 requests, 318 passed. Sampling 128 multi-reference requests with both sources gave 62 two-title and 66 three-title queries, 280 candidate IDs and 2,500 common comparisons. The two sources preferred the same title 2,144 times (85.76%). Each arm received 1,024 rows, with 356 distinct pair directions differing between pure arms. All adapters ran on the RTX 5060 and were reloaded before scoring.

| Model or label source | Vote nDCG@10 | Teacher pair accuracy | Order tau | 95% interval for nDCG change vs hybrid |
|---|---:|---:|---:|---|
| Hybrid | .3137 | 62.62% | — | — |
| Base Qwen3 | .2989 | 53.47% | .658 | — |
| Teacher | .3063 | 55.94% | .364 | [−.0273, +.0118] |
| Community | .3026 | 52.22% | .404 | [−.0304, +.0077] |
| Mixed | .2925 | 53.31% | .382 | [−.0413, −.0019] |

On 119 single-reference development cases, teacher minus community nDCG averaged +.0037 with a paired 95% interval of [−.0102, +.0178]. The same contrast for teacher agreement was +3.73 percentage points [+0.87, +6.59] across 117 stable cases with 3,046 pairs. Teacher agreement is an imitation metric. This comparison provides little evidence that community data explains the earlier nDCG drop. The mixed student underperformed hybrid in this run. All three students were more sensitive to input order than the untuned model. Retain hybrid and test generalization on the multi-reference task directly before inferring performance on that task.

## How much does the query matter?

Use the teacher-export-v3 snapshot from the first 83 paired batches, containing 3,544 stable teacher requests including the original 898. The probe samples 256 multi-reference requests unused by the three matched students. Individual titles can recur. This is a development probe inside the larger training pool. Do not use its scores to evaluate models trained on the entire pool.

```sh
d=.tsugimi/paired-v1
for variant in original rotated; do
    p=.tsugimi/probe-$variant
    set -- .tsugimi/scale-v1 .tsugimi/teacher-export-v3 "$d" "$p"
    if [ "$variant" = rotated ]; then set -- "$@" --rotate; fi
    .venv/bin/python -m evals.retrieval.multi_probe "$@"
    for arm in teacher community mixed; do
        scripts/student predict "$d/$arm" "$d/run-$arm" \
            --request "$p/prompts.jsonl" --output "$p/$arm.json"
    done
    .venv/bin/python -m evals.retrieval.multi_probe "$@" --score
done
```

Use only pairs covered by both sources. Average accuracy across both candidate orders, then across requests. For the title control, rank each candidate by its community training wins plus one, divided by total training comparisons plus two, with half credit for a tie. For the rotated control, replace each query with the next query while holding the candidate list, order and labels fixed.

| Method | Astra accuracy | Community accuracy | Community accuracy with rotated query |
|---|---:|---:|---:|
| Title win rate | 72.87% | 80.05% | 80.05% |
| Base Qwen3 | 50.46% | 50.58% | 50.25% |
| Teacher student | 73.85% | 75.39% | 74.08% |
| Community student | 74.77% | 80.78% | 79.75% |
| Mixed student | 74.45% | 78.52% | 78.22% |

A title-only rule recovers most of the apparent gain. For a harder diagnostic, match opposite preferences for the same title pair one to one in sample order, giving both directions equal weight. A fixed title order scores 50%. On 91 community reversals, teacher, community and mixed students scored 64.01%, 57.97% and 60.99%. With the wrong query they still scored 62.36%, 59.07% and 59.89%. The remaining candidates can also supply clues. These pairs are correlated. For the next test hold the entire list fixed while changing only the request, and solicit independent judgments where the correct preference should reverse.

## Different request mixes · 2026-12-14

The separate arms-v1 experiment used 128 requests per arm with 3,281 teacher comparisons, 2,664 community comparisons and 2,960 in the mixed arm. After an initial CUDA failure before checkpoint creation, all three completed with synchronous error reporting. The matched experiment ran with normal asynchronous execution. Both reports replayed successfully.

| Training recipe | Vote nDCG@10 | Teacher pair accuracy | Order tau | 95% interval for nDCG change vs hybrid |
|---|---:|---:|---:|---|
| Teacher, single reference | .2823 | 56.91% | .363 | [−.0507, −.0129] |
| Community, multiple references | .2958 | 51.48% | .432 | [−.0363, −.0002] |
| Mixed | .2930 | 55.09% | .220 | [−.0399, −.0026] |

All three point estimates fell below hybrid. Teacher minus community was −.0135 [−.0333, +.0057]. These runs change both the label source and the distribution of requests and candidates. Use the matched experiment above for a cleaner comparison. No model was promoted.

## Completed teacher queue · 2026-12-14

Six independent Astra workers processed 313 batches in each direction. Left ranges were 000–155 and 156–312. Right ranges were 000–155, 156–218, 219–265 and 266–312. The completed export is .tsugimi/teacher-export-v6. With every batch present, rerun collection to a new directory. Replay reproduced both request and training files byte for byte.

| Query type | Retained |
|---|---:|
| Prior single-reference judgments | 898 |
| Two references | 3,012 |
| Three references | 2,943 |
| Genre constraints | 3,966 |
| Total distinct queries | 10,819 |

Of 10,000 newly judged queries, 9,921 passed, 77 failed agreement and two had an abstention. Only the 281,658 agreed preferences are supervised. All 86,552 presentations passed the independent audit with 4,603 distinct candidate IDs, at most 492 appearances per candidate before rotation and 1,997 similarity benchmark families excluded. The train.jsonl SHA-256 is `fa37028dbf58590325329accdec6901e0a74bc3cd70ab09420d9a678beb9e612`.

Among retained multi-reference queries, the teacher confirmed 104,422 audience comparisons, contradicted 14,384 and left 5,853 uncovered. For constraints the corresponding counts were 63,454, zero and two. Near-perfect agreement on explicit tags is expected. Repeated model judgments and synthetic queries do not establish human relevance. The six small experiments above ran on frozen subsets, before the full export. Reserve a fresh query-sensitive evaluation set before training against this whole file.

Run `scripts/student preflight .tsugimi/teacher-export-v6` and repeat with `--readout relevance`. Both checked 86,552 inputs. Letter scoring peaked at 392 tokens and consumed 23,794,858 unpadded tokens per epoch. Relevance scoring peaked at 594 and consumed 31,441,394.
