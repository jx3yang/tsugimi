# Local blind review

Use one trusted Linux workstation and a private directory outside the repository. Start with the [pilot rehearsal](experiments.md#runnable-pilot-rehearsal) through the prepare step. The example below replaces the step that manually writes grades. Choose a fresh TSV filename for each judge.

```sh
.venv/bin/python -m evals.retrieval.annotate "$scratch/run/pool.jsonl" "$scratch/reviewer-1.tsv"
```

Open [the review page](http://127.0.0.1:8010/) on the same machine. The optional `--port` changes the loopback port. Stop with Ctrl+C and run the same command to resume. Keep the console local and do not expose the port through a proxy or shared tunnel. The browser needs no JavaScript or network resources.

Each card presents the request, medium and one candidate in the shuffled review order. The card number is a navigation position. The UI reads only the blind pool and this judge's own progress. It rejects unexpected fields such as ranks or prior labels. Follow the [judgment rubric](golden-dataset.md).

- **2** means a strong match that satisfies the hard requirements.
- **1** means the work meets requirements but misses a preference.
- **0** means unrelated or violates a hard requirement.
- **Unsure** leaves the pair unjudged. It will return after other pending cards. If only one remains, it stays on screen.

Use Previous and Next to revise a saved grade. Clear grade removes the pair from the TSV. Every choice atomically replaces the file with the current three-column judgments. The adjacent `.tsv.pool-sha256` fingerprint binds the file to the original pool and order. Keep it with the TSV. Use a new filename when the pool changes. If a second tab has changed grades, reopen the review page before saving.

For the single-judge rehearsal, score a completed file with the same catalog and captured run.

```sh
.venv/bin/python -m evals.retrieval.pilot --root "$scratch" "$scratch/queries.jsonl" "$scratch/run" score "$scratch/reviewer-1.tsv"
```

For real development data, collect independent reviews separately and adjudicate differences before scoring. Give reviewers only their authorized pool. Keep the private run manifest with the evaluation owner. Unknown pairs need additional evidence before they can count as judged. No scores or review data are uploaded.
