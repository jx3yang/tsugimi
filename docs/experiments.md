# Offline retrieval experiments

Use `scripts/experiment --benchmark` for the [Jina-MLP versus hybrid replay](ranking-heads.md#experimental-default) on historical community data. The human review runner below requires independent judgments.

The [runner](../evals/retrieval/experiment.py) covers mechanical smoke checks and human development judgments for the [golden dataset protocol](golden-dataset.md). It implements C5 candidate and ranked-list comparisons using the shared [Retriever contract](../src/tsugimi/contracts.py). Keep private data outside the checkout. The owner of the benchmark should retain sealed requests separately. The runner rejects any split except smoke or development, and refuses mixed splits.

## Current development runs

No human labelers are available. Run these commands on the prepared private research checkout. The structural, proxy and optional blind model reviews follow the [operational contract](golden-dataset.md#operational-evaluation-without-human-labels).

```sh
.venv/bin/python -m evals.retrieval.intent_eval .tsugimi/research.sqlite .tsugimi/benchmark.jsonl --resolver experiment --stress
.venv/bin/python -m evals.retrieval.benchmark .tsugimi/research.sqlite .tsugimi/benchmark.jsonl --workers 4
scripts/experiment --benchmark
.venv/bin/python -m evals.retrieval.expansion
```

The structural benchmark above uses the metadata engine. Intent evaluation exercises the resolver in isolation. The final two commands measure community recommendation recovery with different interventions. Keep synthetic fixtures and model preferences out of human qrels. The following human review procedure is deferred except for synthetic rehearsals.

## From requests to a report

1. Export a sanitized projection to queries.jsonl. Give each request a unique qid, query, kind (anime, manga or all), split (smoke or development) and optional task (defaults to lookup). Keep hidden answers and grouping metadata elsewhere. An example line follows.

```json
{"qid":"q1","query":"a lighthouse","kind":"anime","split":"development","task":"plot"}
```

2. Load the same permitted documents into each method. Supply their identifiers, titles, medium and displayable evidence as Document objects. The runner gives each retriever only query text, medium and a limit of 100. Capture one set of results before assigning judgments, especially for nondeterministic retrievers. The following snippets assume documents, methods and release are supplied by the experiment owner. Use versioned method names and archive the corresponding settings.

```python
from dataclasses import asdict
import json
from pathlib import Path
from evals.retrieval.experiment import Run, blind_pool, collect, leaderboard, load_cases

queries = Path("queries.jsonl")
cases = load_cases(queries)
run = collect(cases, methods, documents, release=release)
Path("run.json").write_text(json.dumps(asdict(run)), encoding="utf8")
rows = blind_pool(run, cases, documents, seed=17)
Path("review.jsonl").write_text(
    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8"
)
```

3. Give each independent judge a separately shuffled review file using a different seed. Supply permitted evidence only. The reviewer sees the request and candidate records without method names, ranking positions or grades. The pool includes every top-ten work, up to five deterministic deeper candidates per request and any previously judged works supplied through load_cases. Add independent reader nominations during adjudication. The review file is private. Keep raw grades and reasons separate from the method owner.
4. Resolve disagreements and write qrels.tsv with three tab-separated fields per line and no header. The columns are query ID, positive integer work ID and grade (0, 1 or 2). Omit unresolved pairs. No-match requests require their own assessment. The report rejects unjudged top-ten works, missing positives, unknown works, filter violations and duplicate IDs. Empty results count as misses on answerable requests. A retriever exception fails the experiment so its requests cannot silently disappear.
5. Restore the captured run to score the frozen ranks. Keep requests in their original order. The runner checks input and ranking hashes for drift. These checksums detect accidental changes and do not authenticate files.

```python
run = Run(**json.loads(Path("run.json").read_text(encoding="utf8")))
judged = load_cases(queries, Path("qrels.tsv"))
report = leaderboard(run, judged, documents)
print(json.dumps(report, indent=2))
```

When judgments already exist, compare(judged, methods, documents, release=release) performs collection and scoring together. To add a challenger, pool its top results and rescore all methods against a common judgment set before comparing.

## Reading the leaderboard

The table sorts by macro-average nDCG@10 with method name as a deterministic tie break. Inspect the medium/task slices before interpreting the overall average. Known-target lookups prioritize Hit@1 and MRR@10. Pooled Recall@100 estimates candidate coverage using grades 1 and 2. The judged fraction is over returned IDs, capped at 100 per request, and is null when a method returns nothing. Check the empty query count alongside it.

This is a development report. Promotion also requires independent human judgments, paired uncertainty estimates, performance budgets and the controlled final comparison described in the protocol. No real human labels are included.

Run `uv run python -m pytest -q tests/test_eval_experiment.py tests/test_metrics.py` from the repository root to exercise the contracts.

## Runnable pilot rehearsal

From the project root, the following commands use only synthetic data and write temporary output outside the repository. The grade example is valid only for this fixture.

```sh
scratch=$(mktemp -d)
uv run tsugimi --root "$scratch" demo
echo '{"qid":"A","query":"coastline","kind":"manga","split":"smoke","task":"plot"}' > "$scratch/queries.jsonl"
uv run python -m evals.retrieval.pilot --root "$scratch" "$scratch/queries.jsonl" "$scratch/run" prepare --seed 12
cat "$scratch/run/pool.jsonl"
printf 'A\t3\t2\nA\t11\t0\n' > "$scratch/qrels.tsv"
uv run python -m evals.retrieval.pilot --root "$scratch" "$scratch/queries.jsonl" "$scratch/run" score "$scratch/qrels.tsv"
```

The prepare command creates a new folder and refuses to overwrite an existing one. Only pool.jsonl is intended for blind review. Keep private.json with the evaluation owner. Report generation reuses the saved rankings and refuses a different catalog release. The default encoder is a synthetic term-count control. A trusted local encoder can be supplied to prepare with --model PATH. Record the model digest independently for any real experiment.

## Experimental TypeSafe Jev decisions

Run `uv run python -m evals.retrieval.jev_demo` from the checkout. The default transport is a deterministic local double, even if a key is present. This six-request rehearsal compares lexical, term-count vectors, hybrid, routed and reranked lists against the same fictional judgments. It exercises the code path only. Jev is absent from serving, normal evaluations and the application wheel.

- [Choice](https://docs.typesafe.ai/primitives/choice) selects lexical or hybrid. The router sees request and medium. An exact alias bypasses remote decisions. Routing cannot change filter constraints.
- [Score](https://docs.typesafe.ai/primitives/score) grades relevance on a continuous 0–2 scale. The judge sees request, candidate medium, title and up to 1,200 plot characters. The separate reranker orders the first three hybrid candidates by descending score, preserving ties and the tail. Model judgments stay outside human labels and the sealed benchmark.
- Confidence below 0.75, provider failure, malformed decisions or exhausted budget preserve the hybrid order. The threshold is provisional. Cache results, including failures, only within one sequential run. No paid retries. Inspect bypasses, fallbacks, versions and usage before interpreting rankings.

**Optional paid rehearsal.** Only after approving external transmission and spend, supply TYPESAFE_API_KEY through the environment and append `--live --max-calls 12` to the command. The [System One API](https://docs.typesafe.ai/introduction/quickstart) receives only built-in fictional data from this CLI. Use a cap from 1 to 12 shared across both methods. The cap counts attempted requests, not dollars. Routing runs first so low caps can starve reranking. Review [current pricing](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost) before running. Reported token counts omit unknown usage on failed requests. A missing usage count prevents a reliable spend estimate.

Before considering adoption, use permitted development cases, pin the evaluated model version, calibrate confidence against independent labels, and compare quality, fallback rates, latency and total cost against both local methods and any paid alternative. The current serving path has no paid inference. Adding a hosted call alone increases its API costs.
