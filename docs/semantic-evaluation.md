# Full-catalog retrieval experiments

M2 · C4–C5 and C9–C12 · 2026-12-14

Use the [research database](mal-bulk.md#build-the-local-research-index), [MiniLM index](vectors.md), [local Qwen signals](enrich.md) and [cross-encoder](cross.md). The last two are optional. These are earlier retrieval controls. The [current research comparison](ranking-heads.md#experimental-default) uses hybrid candidates with a learned Jina-MLP reranker. Deployment awaits independent judgments. Keep weights, snapshots, prompts containing source text, ranking captures and reviewer files local. Use a stable database and a fresh destination for each capture.

## How ranking works

- An exact title lookup retains lexical priority. Unresolved reference names stop recommendation retrieval. The metadata path stays available without model dependencies.
- For similar titles, dense retrieval uses the mean of the reference vectors. Hybrid retrieval weights metadata similarity at 65% and dense similarity at 35%. The optional expansion interpolates 20% of a single embedding of model-selected tags into the reference vector. Explicit exclusions also remove conflicting expansion terms. Missing enrichment leaves the original vector unchanged.
- For genre queries all positive and negative constraints apply to the catalog fields. A positive facet phrase supplies a dense query. Hybrid uses 0.30 times its similarity plus the existing rating and entry priors. With only exclusions, eligible titles compete on priors. A missing tag cannot guarantee absence of the underlying content.
- Free-text dense search strips common introductory phrases. Hybrid fuses the top 100 lexical and top 100 semantic hits using reciprocal ranks with offset 60. An inferred series may match through a special or later season. When title prefix and format corroborate the relationship, return the first TV entry and preserve matched_work_id. Requests naming a season, film, special or sequel bypass that substitution.
- Optional cross ranking pairs a synopsis or query with available candidates in the first 30 positions. Blend initial rank at 65% and cross rank at 35%. Leave upcoming slots fixed. Invalid scores trigger a fallback flag and keep the initial order. Rank is authoritative. The original score and uncalibrated logit use different units. A model loading failure stops the requested experiment.
- The inferred franchise, release and diversity [rules](retrieval.md#recommendation-ranking) still apply. The unfiltered BM25 diagnostic bypasses recommendation rules and measures the earlier failure mode.

## Reproduce

```sh
db=.tsugimi/research.sqlite
py=.venv/bin/python
for method in dense hybrid
do
  OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false "$py" -m evals.retrieval.benchmark "$db" .tsugimi/benchmark.jsonl --method "$method" --workers 4
done
"$py" -m evals.retrieval.targets "$db" evals/retrieval/examples/target-smoke.jsonl --cross .cache/cross
scratch=$(mktemp -d)
echo "$scratch"
"$py" -m evals.retrieval.capture "$db" evals/retrieval/examples/recommend-smoke.jsonl "$scratch/rankings.jsonl" --enrichment .tsugimi/enriched-v2.jsonl --cross .cache/cross
"$py" -m evals.retrieval.research_review prepare "$db" "$scratch/rankings.jsonl" "$scratch/run"
"$py" -m evals.retrieval.annotate "$scratch/run/pool.jsonl" "$scratch/one.tsv"
```

Follow the [review protocol](research-review.md) to score completed judgments and compute paired bootstrap intervals. Capture uses independent methods on the same queries. Expanded and cross each change one component of hybrid. Use the raw baseline to spot reference leakage. Skip the corresponding optional flags to omit a model.

## Local results

The [10,000-case suite](benchmark-generation.md) exercised metadata, dense and hybrid separately. All 1,500 intended lookups ranked first. No detected structural failures across the 5,000 similarity and 3,500 facet requests. One upcoming result appeared in 2,135 metadata lists, 2,692 dense lists and 2,390 hybrid lists. Full model coverage for MiniLM includes genre/tag or title fallbacks for missing plots. The LLM ran on nine selected reference works only. It can emphasize incidental tags. The cross-encoder and Qwen were evaluated on small samples, outside the 10,000-case run.

The separate ten-prompt plot test asks for a specific title. Only that ID is relevant. Missing the intended ID counts as zero even if another story is similar. This development set helped diagnose and fix sequel substitutions. Results cannot estimate performance on fresh queries.

| Method | Hit@1 | Hit@10 | nDCG@10 |
|---|---:|---:|---:|
| BM25 | 3/10 | 7/10 | 0.472 |
| MiniLM | 2/10 | 6/10 | 0.406 |
| Hybrid | 7/10 | 9/10 | 0.826 |
| Hybrid plus cross-encoder | 6/10 | 9/10 | 0.769 |

Hybrid missed the intended dungeon-cooking title in the first 100 results. The extra ranking stage demoted one correct first result. Both are regression candidates. The [ten-request review sample](../evals/retrieval/examples/recommend-smoke.jsonl) yielded 358 blind cards across six methods. The sample covers similar titles, genre filters and plot descriptions. No reviewer grades are included. Keep its scores separate from the independently collected golden dataset.

## Optional English stemming

Add --stem to the targets command or to research-search --method hybrid. A temporary SQLite Porter index matches inflected English synopsis terms. Use the better lexical rank from the regular and stemmed searches once per item before fusion. On the same development set, the dungeon-cooking target moved from outside the first 100 to rank 12, then rank eight with the cross-encoder. Hybrid nDCG@10 dropped to 0.776, while hybrid with cross ranking reached 0.788 and hit all ten targets within ten. This experiment stays opt-in. The original blind capture used no stemming.
