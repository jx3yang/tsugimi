# Independent judgment and adjudication

C5 · Use the same frozen database and rankings for both [research review](research-review.md) runs. The following commands assume a new private directory in `$folder` and a local capture in `$rankings`. The evaluator keeps the capture and manifests private.

```sh
.venv/bin/python -m evals.retrieval.research_review prepare .tsugimi/research.sqlite "$rankings" "$folder/first" --seed 42
.venv/bin/python -m evals.retrieval.research_review prepare .tsugimi/research.sqlite "$rankings" "$folder/second" --seed 73
```

Each reader independently uses the [annotation UI](annotation.md) with only their assigned pool. For instance, the first reader's command follows. Use second for the other reader. Do not share the readers' progress, private rankings or annotations. Preserve each grade file and its adjacent fingerprint. Stop the UIs and freeze the files before reconciling them.

```sh
.venv/bin/python -m evals.retrieval.annotate "$folder/first/pool.jsonl" "$folder/first/grades.tsv"
.venv/bin/python -m evals.retrieval.adjudicate "$folder"
```

The evaluator verifies both complete, stamped reviews and compares all card fields by query and work ID regardless of display order. The report gives the fraction of pairs graded identically, the number of disagreements, severe 0-versus-2 conflicts and linearly weighted Cohen's kappa before adjudication. Kappa uses the absolute grade difference and independent reviewer marginals. It is null when the expected disagreement is zero. Independence remains an operational requirement. The program cannot verify who supplied grades.

If any cards differ, only those cards appear in the new blind disputes pool. A third reviewer applies the [same rubric](golden-dataset.md#4-find-and-judge-relevant-works) without seeing the original grades. Unsure remains unresolved until evidence supports a judgment.

```sh
.venv/bin/python -m evals.retrieval.annotate "$folder/disputes/pool.jsonl" "$folder/disputes/grades.tsv"
.venv/bin/python -m evals.retrieval.adjudicate "$folder"
```

When finalized is true the output contains original agreements and the adjudicator's grade for each conflict. Unanimous reviews finalize immediately. The output is stamped for the first pool. Keep the original files for audit. Use a fresh directory for any revision.

```sh
.venv/bin/python -m evals.retrieval.research_review score "$folder/first" "$folder/final.tsv"
```
