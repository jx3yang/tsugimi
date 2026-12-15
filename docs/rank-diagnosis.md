# Why the students trail hybrid

M2 · C5 and C10–C13 · 2026-12-14. The six [student experiments](student-experiments.md) used 128 distinct queries each. The later 10,819-query export has never been used for a full training run. These are exploratory development results. No serving changes.

## Where the loss comes from

Replaying the six saved runs recovered the original scores on 119 single-title requests. The eight candidates were identical. Positions nine and ten stayed fixed. A family received gain for at least three recorded 2022 suggestions. Absence of suggestions is not a negative human judgment. The paired teacher student won 42 cases against hybrid, lost 52 and tied 25. Its mean difference was −.00745 with a paired 95% interval [−.02732, +.01184]. There is no clear separation from hybrid on this sample. Astra itself won 68, lost 24 and tied 27.

| Method | Vote nDCG@10 | All counts | 2025 membership | Same first title as Astra |
|---|---:|---:|---:|---:|
| Hybrid | .3137 | .3845 | .5022 | 37 |
| Astra | .3657 | .4274 | .5442 | 119 |
| Base Qwen | .2989 | .3678 | .4908 | 17 |
| Teacher student, paired multi-reference | .3063 | .3754 | .4925 | 23 |
| Teacher student, single-reference | .2823 | .3526 | .4802 | 20 |

The [suggestion sources](teacher-audit.md) overlap. Relaxing the threshold or using the newer graph preserved the ranking of these methods. The best student also agreed with only 55.94% of stable teacher pairs after merging opposite presentations. Hybrid reached 62.62%. Sparse votes alone cannot explain the imitation gap.

| First choice of hybrid and Astra | Cases | Hybrid | Paired teacher student | Astra |
|---|---:|---:|---:|---:|
| Same | 37 | .4385 | .3880 | .4573 |
| Different | 82 | .2575 | .2694 | .3244 |

The student retained only 8 of the 37 shared winners. This subgroup accounts for more than the net deficit. The other 82 cases partly offset it. This is a retrospective breakdown using teacher outputs. It cannot be used as an inference rule without running the teacher.

| Request | Observed movement | Hybrid → paired student nDCG |
|---|---|---:|
| Kabaneri of the Iron Fortress | Attack on Titan (101 suggestions) fell from first to seventh. Deadman Wonderland took first. | .658 → .261 |
| Girls & Panzer | High School Fleet (28) fell from first to sixth. A-Channel took first. | .427 → .152 |
| Attack on Titan | Vinland Saga (20) displaced Kabaneri (101) to second. | .823 → .783 |
| Howl’s Moving Castle | Castle in the Sky (8) displaced Cinderella Monogatari, which had no recorded suggestions. | .467 → .659 |

Preserving hybrid's first title and reranking the remaining seven gave .3153 for the paired teacher student. The change versus hybrid was +.00158 [−.00533, +.00872]. This retrospective control helps locate damage. It provides insufficient evidence for deployment.

## What the two adapters learned

One GPU replay per checkpoint evaluated the original list in both orders, the next request on that same list, three cyclic shifts with their reversals, then the first training presentation and its reversal for each training request. The exact original ballot was reproduced 237/238 times for the paired student and 238/238 for the single-reference student. Both reproduced original nDCG to four decimals.

| Diagnostic | Paired teacher student | Single-reference teacher student |
|---|---:|---:|
| Training pair accuracy, first presentation / reverse | 88.1% / 81.9% | 83.3% / 76.8% |
| Held-out pair accuracy, first presentation / reverse | 53.1% / 53.6% | 54.6% / 54.8% |
| Same winner across raw forward and reverse ballots | 8/119 | 11/119 |
| Same merged winner after swapping requests | 83/119 | 94/119 |
| Same merged winner after shifting one slot | 59/119 | 77/119 |
| nDCG with wrong request | .2995 | .2884 |
| nDCG after shifting one slot | .2930 | .2891 |

Raw accuracy averages within each request before averaging across 117 stable evaluation requests or 128 training requests. The paired training labels use the intersection with audience pairs and multiple references. The single-reference experiment also shows a large gap despite matching the broad intent. The results suggest poor transfer and strong dependence on position. They do not isolate the effect of model size. Distillation uses pair directions without teacher confidence or a special penalty for losing the first result. Students see only titles and five genre tags at most, while hybrid has weighted metadata, dense similarity and quality adjustments. Astra also got the short cards and beat hybrid, so limited cards alone cannot explain the difference.

Next freeze a new evaluation set with identical lists and contrasting requests. Compare current training with a loss that penalizes disagreement across permutations of the same list and weights top choices. Test richer evidence and a hybrid-preserving reranker separately. Require improvements over title-only and swapped-query controls before scaling. Keep this evaluation set out of model selection for release.

## Replay

Use the original private artifacts, [student environment](llm-student.md) and frozen ratings snapshots. Choose an unused directory.

```sh
p=.tsugimi/diagnose-v1
.venv/bin/python -m evals.retrieval.rank_diagnosis "$p" --prepare
for name in paired-v1 arms-v1; do
    d=.tsugimi/$name
    scripts/student predict "$d/teacher" "$d/run-teacher" --request "$p/$name.jsonl" --output "$p/$name.json"
done
.venv/bin/python -m evals.retrieval.rank_diagnosis "$p" > "$p/report.json"
```

The report includes the per-request titles, vote counts, rankings, scores and matched comparisons. For same_top and agreement the order is wrong request, then shifts one through three. Score arrays use thresholded votes, all votes and 2025 membership.
