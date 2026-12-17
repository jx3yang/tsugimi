# Evaluating anime discovery

M2 · C5, C9–C13 · Proposed development protocol, 2026-12-16. The [pilot requests](../evals/retrieval/anime-discovery.jsonl) are authored examples. They do not estimate traffic frequency. No calibrated judge or reader satisfaction score is available.

The [expanded suites and retraining plan](anime-benchmarks.md) record the new title sample, synthetic discovery requests, tuned pilot failures and routing experiments. The following protocol remains the basis for subjective judgments.

## Replace the expansion, preserve the baseline

Keep the 119 historical single-title requests for regression only. They contain 109 TV references, eight films and two streaming series. No additional graded query survived the strict training and reserved-family exclusions in the [previous expansion](binary-development.md). Do not relabel existing training queries as a fresh evaluation. Move the mixed-media study to the [backlog](backlog.md).

For the next title study, sample references before training a new version. Reserve whole franchises across training inputs, candidate contexts, reversed labels and evaluation. Inventory available evidence first. Sample across TV series, streaming series and feature films, with separate audience-size bands and a distinct missing-data group. Keep low-popularity series in scope. Exclude music videos, promos, recaps and experimental shorts from both references and candidate pools. Preserve narrative series with short episodes and music-themed stories. A blanket ten-minute rule loses two real TV series in the 119. Inspect ambiguous formats separately and count unknowns. These are proposed benchmark rules. The live catalog and retrieval filters are unchanged.

Report family nDCG@10, Recall@10, Recall@100 and complete retrieval misses against community suggestions. Include misses. Never merge binary and vote-weighted gains. Report the number of independent franchises and uncertainty per slice before claiming a general improvement.

## What does a useful first screen look like?

Start with eight request groups, each with an original, a paraphrase and a changed preference. Run all 24 strings end to end, including title resolution, and keep each group together. Test the request as typed before any manual correction. Record routing, resolved IDs, interpretation, constraints, candidate IDs and ordered results. Compare each model on the same list when isolating ranking. For overall product comparisons retain each system's actual retrieval.

For “chill and comfy”, evaluate warmth, pace and sustained threat independently. A gentle show can have a sad setting. Treat explicit exclusions such as “nothing bleak” separately from the broad request. Avoid adding unspoken requirements like a guaranteed happy ending.

| Grade | Evidence for this request |
| --- | --- |
| 3 | Central story and tone make a strong match. For comfort, everyday warmth and low stakes are both supported. |
| 2 | Good match with a caveat, such as a gentle journey through a melancholy setting. |
| 1 | A weak connection, such as one peaceful subplot in an otherwise tense story. |
| 0 | Clear mismatch or verified violation of an explicit requirement. |
| Unknown | The supplied evidence cannot establish the requested property. Never infer safety, an ending or a lack of disturbing content from silence. |

Use the same grade meanings for the other groups, replacing comfort with their stated criteria. Record a short supporting fact and caveat per item. Check verifiable constraints such as film duration, format and excluded franchise directly. Keep unsupported or subjective constraints marked separately.

## How to judge without human labelers

1. Before comparing systems, freeze the rubric, cases, competing methods and evidence budget. Pool each system's top ten by franchise, add a small fixed set of relevant-looking alternatives and hard distractors, and require all displayed titles to be present. Include gentle-but-bleak, relaxing-and-warm and high-tension controls. Separate reference resolution errors from ranking errors.
2. Apply [blind review](golden-dataset.md#blind-model-review-procedure) to the same pool in two isolated judge sessions with reversed order. Supply the original request and identical permitted evidence for every item. Hide model identities, scores, popularity, retrieval order and generated query rewrites. For mood, withhold the matching genre tags in the primary review to avoid simply rewarding the tag expansion. Where permitted, use independent descriptions of tone. Synopsis-only judgments measure apparent fit from available text.
3. Require the judge to follow preference flips on clear controls, abstain when evidence is insufficient and preserve remapped winners on order controls. Reject fabricated IDs, omissions and unsupported claims. Report agreement, abstention, order sensitivity and invalid outputs. If probes fail, publish only mechanical findings. Keep judge ballots out of training. No private catalog text sent to external services without authorization.
4. Use agreed grades for scoring. Flag disagreements for review and mark unresolved slots unknown. Publish coverage and lower/upper bounds for unknown slots. Resample by request group, never by paraphrase. Eight groups are a pilot for debugging. Freeze a larger independent set before selecting models.

## Scorecard

- **Primary: useful choices in the first five.** Count distinct eligible families graded 2 or 3. Report the fraction of requests with at least three such choices and mean count out of five. Missing results and duplicates add no choices. For uncertain cases show the range if all unknowns fail versus pass. Report confirmed hard violations separately, targeting zero.
- **Ranking quality:** use pooled nDCG@10 with gains 0, 1, 3 and 7 for agreed grades 0–3. Normalize against the best ordering of the shared judged pool. Report only fully judged pools with positive ideal gain, plus counts excluded for no evidence or no relevant alternative. Do not claim catalog recall for subjective intent.
- **Intent sensitivity:** report whether the same models retain strong choices after paraphrasing and improve fit to a changed preference. Cross-grade both lists against both requests and compare the matching list with the swapped one. Report top-five overlap as a diagnostic only. Two different lists can both be excellent.
- **Failure location:** distinguish wrong parsing, no suitable candidate in the judged pool and poor ordering of suitable candidates. Inspect a sample deeper in the shortlist before attributing a miss to retrieval. Report cold-start and popular titles separately.

## Live smoke check

On revision `26c0d7b`, the following three probes ran before the pilot was written. They are examples for designing checks and do not provide relevance labels.

```sh
scripts/experiment --method tuned --k 5 "animes that are chill and comfy" "I want something relaxing to watch before bed" "I want something tense and suspenseful"
```

The first two shared two titles in their top five. The first and third shared none. The comfort results began with *Mushishi* and *Shoujo Shuumatsu Ryokou* (Girls’ Last Tour). The second title has an Iyashikei tag and a war-torn setting. A tag alone cannot decide whether the result satisfies a viewer who explicitly wants to avoid bleak settings. The current [discovery code](../training/discovery.py) already expands comfort terms into Iyashikei and slice of life, so using those same tags as truth would reward the implementation by construction.
