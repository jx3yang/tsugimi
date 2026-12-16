# Blind relevance review of saved anime rankings

When comparing Jina-MLP and hybrid, freeze ordered work IDs for both methods. The experiment CLI displays titles, so its JSON alone cannot populate this ID-based review. See [current ranking design](ranking-heads.md#experimental-default).

M2 · C5, C9–C13. Compare captured rankings of the same local anime catalog without rerunning a model during judging. This workflow consumes existing method outputs and requires explicit grades. It does not collect consent or establish publication rights. Keep the research index, outputs, review evidence and judgments on a trusted local machine. Use only material permitted for the intended reviewers. The source metadata can include spoilers, mature material and incomplete classifications.

## Capture the inputs

Freeze the [research catalog](mal-bulk.md#build-the-local-research-index) and produce a private rankings.jsonl with one row per request. For example, the following fictional IDs demonstrate the shape.

```json
{"qid":"p1","query":"anime like Moon Harbor","task":"similar","kind":"anime","split":"smoke","rankings":{"metadata-v1":[12,14],"candidate-v1":[14,16]}}
```

Use internal Tsugimi work IDs in descending order for each method. Pass the same method names on every row. Supply up to 100 distinct IDs. An empty method is a miss if another method supplies candidates. Investigate a query where every method is empty separately. Keep the ranking method version, parameters, model and code revisions with the capture. Check that the database is unchanged between ranking and preparation.

The only optional fields are kind (anime) and split (smoke by default). A single split is required. Reserve development for approved human requests. Keep synthetic cases in smoke and sealed cases outside this tool. Exercise the pipeline on a small sample before requesting human effort for a larger study.

## Prepare and judge

Use a new folder per reviewer and a distinct seed to vary the order of the same candidates. Do not expose private.json or the saved rankings to judges. The pool includes every unique top-ten candidate and up to five sampled deeper results per request. Cards include source credits, available metadata, and either a synopsis or fallback tags. Only pool.jsonl and the individual judge's own progress are needed by the [local annotation UI](annotation.md).

```sh
scratch=$(mktemp -d)
echo "$scratch"
.venv/bin/python -m evals.retrieval.research_review prepare .tsugimi/research.sqlite "$rankings" "$scratch/run" --seed 42
.venv/bin/python -m evals.retrieval.annotate "$scratch/run/pool.jsonl" "$scratch/judge.tsv"
```

Set the shell variable rankings to the captured JSONL path first. Retain the displayed scratch directory to resume. Follow the [rubric](golden-dataset.md#4-find-and-judge-relevant-works). For similar-to queries, a reference or excluded franchise entry violates the request. Leave insufficient evidence ungraded pending review. Resolve differences between independent readers and retain adjudication notes before interpreting development scores.

## Score a completed review

```sh
.venv/bin/python -m evals.retrieval.research_review score "$scratch/run" "$scratch/judge.tsv"
```

The scorer uses frozen evidence and rankings. It verifies the pool hash, annotation fingerprint when present, exact coverage of the reviewed pairs, and existing experiment input and ranking hashes. For separately adjudicated TSVs use a fresh filename and exactly the same query/work pairs. A missing pair, extra pair, invalid grade, or request without a positive judgment stops scoring. Never replace an unknown with zero.

Read macro nDCG@10, MRR@10, Hit@1 and pooled Recall@100 alongside task slices, empty counts and judged fractions. Pool coverage can favor the contributing methods. Recall depends on available candidates and remains approximate, especially with truncated lists. Human scores are evidence only for the judged cohort. This workflow leaves [structural checks](benchmark-generation.md) independent.

## Compare two methods on the same graded requests

Use the method names captured in the rankings file. Keep the output private because it contains per-query deltas.

```sh
.venv/bin/python -m evals.retrieval.compare_review "$scratch/run" "$scratch/judge.tsv" metadata-v1 candidate-v1 --seed 42
```

The comparison runs all review checks before computing challenger minus baseline nDCG@10 for each query. Positive values favor the challenger. It reports both means, the mean paired difference, wins, ties and losses. The percentile interval uses 10,000 resamples with replacement of the paired differences, each of the original request count. The endpoints are the interpolated 2.5th and 97.5th percentiles. A single request produces a point estimate with a null interval.

Use this diagnostic on a cohort where queries are independent. A small pool, reused templates or several requests from one contributor can understate uncertainty. A release comparison still needs the [contributor or session grouping protocol](golden-dataset.md#6-scoring-and-release-rules). Keep task cohorts separate and preregister the method pair before interpreting an interval.
