# Expanded anime training pool

M2 · C5 and C9–C13. The target is at least 10,000 distinct training intents. This pool is separate from the [10,000 synthetic benchmark requests](benchmark-generation.md). Every request has eight candidate titles and explicit preferences for the [Qwen3 LoRA trainer](llm-student.md). Data and model artifacts remain in private local storage.

## Label sources

- **Audience preferences.** Use [aggregate co-likes](audience-training.md) from the private ratings cache for 6,000 two- and three-reference requests. Require candidate support on every reference and agreement in the direction of the preference. Limit each candidate to 450 appearances during audience generation. This reduces concentration on popular works. These scores represent pairwise audience overlap, not direct judgments of multi-title requests.
- **Genre constraints.** Use 4,000 combinations of two required genres and one exclusion. Four candidates have both visible required labels and lack the exclusion across their full genre metadata. Four share at least one required label and explicitly show the excluded genre. Supervise only the 16 cross-group pairs. Check tags against the catalog rather than inferring preferences from missing votes. Incomplete genre metadata can still introduce errors.
- **Astra judgments.** Two independent GPT-6.3 Astra Codex passes rank eight candidates per single-reference request. Reuse the [teacher rubric and agreement rule](distillation.md#procedure). Retain comparisons supported by both answers only for lists with two shared top-three titles and at least 21 of 28 agreeing pair orders. Skip abstentions. These are synthetic model judgments. The previous 24 pilot requests can recur in the expanded generation, so use the new pool alone.

Query identity combines an unordered set of reference families with normalized required and excluded genres. Reject duplicate identities and duplicate normalized texts within the pool and against the benchmark. Exclude all 1,997 single-reference similarity benchmark families from both ends of training. The multi-title split excludes exact benchmark combinations. Individual components of other multi-title requests can overlap. A franchise is assigned by the current catalog heuristic.

Each request receives eight cyclic rotations of a seeded shuffle. This gives each title one appearance per slot and each slot identical counts of winning and losing comparisons. The rotations are correlated and count as one request. This addresses the [slot shortcut](teacher-audit.md#position-diagnostic) at the data level. Measure position sensitivity after training to see whether the model still exploits order.

## Reproduction

Start from the [student runbook](llm-student.md) through the data preparation step. Keep the original evaluation files in .tsugimi/lm-v2. Build the [co-like cache](colikes.md). Use new directory names for new runs.

```sh
teacher=.tsugimi/distill-scale
pool=.tsugimi/scale-v1
scripts/student teacher "$teacher" --count 1280
scripts/student batches "$teacher"
```

Use fresh GPT-6.3 Astra Codex agents, with no shared context between sides. Assign separate workers to each side and batch range (000–019 or 020–039). For each file, apply the teacher brief to SIDE/NNN.jsonl. Only the assigned title and genre cards are visible. Save responses as SIDE/NNN.json mapping each query ID to an eight-letter permutation or JSON null. Preserve the files for exact replay. The collector verifies all batch contents and answers and rejects overwrites with changed grades.

```sh
scripts/student batches "$teacher" --collect
scripts/student pool "$pool" --teacher "$teacher"
scripts/student audit "$pool"
scripts/student preflight "$pool"
scripts/student preflight "$pool" --readout relevance
```

For a deterministic 10,000-query build without teacher calls, omit the teacher and batch steps and run `scripts/student pool .tsugimi/scale-weak-v2`. The default evaluation directory can be changed with --reference. All build modes refuse to overwrite an existing output folder.

The local requests.jsonl contains each unique request once, with source, references, candidate IDs, any constraints and preferred/less-preferred ID pairs. The GPU trainer consumes train.jsonl with title and genre cards and remapped pairs. Each group of eight rows corresponds to one record in requests.jsonl. The manifest data.json records source counts and hashes. The independent audit decodes every training row and checks identities, families, preference direction, position exposure, balance and fingerprints. Preflight tokenizes the file in bounded batches and rejects overlong prompts. Keep raw counts, independent request counts and training presentations separate.

To train a fresh checkpoint, follow the runbook with `scripts/student run "$pool" .tsugimi/qwen3-scale-letter letter`. The pilot's timing and memory measurements apply to 96 training rows. Plan for a much larger workload. The training loop shuffles all rows within each epoch. Its current offline evaluation focuses on single-title similarity. Measure audience and facet intents separately before promoting a mixed student.

## Verified local build · 2026-12-14

| Source | Distinct intents | Pairwise preferences |
| --- | ---: | ---: |
| Aggregate audience overlap | 6,000 | 125,567 |
| Genre constraints | 4,000 | 64,000 |
| Astra | 898 | 22,984 |
| Total | 10,898 | 212,551 |

Of 1,280 single-title requests, 53 had at least one abstention and 29 failed agreement. All 1,280 reference families were unique. Of the 1,198 stable requests, 300 shared a reference family with a benchmark title lookup. The identity check conservatively excludes those requests even though the task differs. For future batches, screen for lookup overlap before spending teacher time. The audience sample includes 3,029 two-title and 2,971 three-title requests.

The audit found 4,614 distinct candidate IDs, with at most 496 appearances per ID across all sources before rotation. Each slot has 212,551 wins and as many losses. Rebuilding from saved judgments reproduced both files byte for byte. The SHA-256 digest of train.jsonl is `ad71198accbc186c63064a2df4e550314d9f4d411f1016c61fff3aee65d5c6ca`.

The supervision mix favors constraints and audience overlap. Compare the mixed student with a teacher-only baseline on identical held-out inputs and report results by intent. The aggregate pool does not measure human relevance.

Both Qwen3 tokenizer checks passed all 87,184 rows against the 1,024-token limit. Letter scoring peaked at 392 tokens with 23,966,922 tokens per epoch. Relevance scoring peaked at 594 with 31,668,530 tokens per epoch. Counts exclude padding.

For mirrored regrading, shared candidate pairs, expanded evaluation coverage and resumable GPU comparisons, use the [student experiments](student-experiments.md).
