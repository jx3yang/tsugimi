# Raw-text diagnostic for query understanding

The [incremental benchmark](incremental-understanding.md) supersedes this comparison for product decisions. The raw-text path here removes existing title handling and measures results before learned ranking.

M2 · C5, C9–C10 · Development protocol before running. Keep serving and the trained ranking models fixed. Use the pinned local catalog, Hybrid priors, family rules and up to 100 candidates for each request. No fitting. New code in training/ with synthetic tests. Run the same 1,000 title, 1,152 topic and 48 implicit requests on both paths. Keep all failures.

- Off passes the raw request directly to MiniLM with no alias lookup, extracted tags, inferred intent or user filters. On uses the deterministic interpreter. Keep works without synopses eligible on both sides. The existing parser already performs query understanding and cannot serve as the off arm.
- For discovery also remove only the semantic hint with routing and predicates unchanged. Measure the missing-synopsis policy separately. A gated local model may replace only the hint if [preflight](ranker-architecture.md#local-discovery-hint-control) succeeds.
- Use the same eligible family targets for title nDCG@10 and Recall@10/100. Count self-recommendations. For discovery measure first-five confirmed violations, unknowns and missing slots, plus full-list checks. Record changed rankings and cross-phrasing overlap as diagnostics only. No subjective relevance claims. Check a real reference, an idiom, an exclusion and strict duration boundaries before scaling. Reject invalid IDs, repeated families, mismatched queries and hidden eligibility changes.

## Results on 2026-12-16

**Keep reference resolution and explicit filters. Leave mood rewriting experimental.** All scores concern retrieval before any learned reranker. This comparison measures the value of the entire interpretation stage. It also isolates the narrower effect of adding a semantic hint to an already interpreted discovery request.

### Titles

Use the [frozen 1,000 reference cases](anime-benchmarks.md#single-title-retrieval) and the same 5,911 eligible works for both arms. Off embeds “Anime like TITLE” exactly as typed. On resolves the seed and supplies its catalog embedding, metadata and franchise exclusion. Both use the same candidate index, quality and entry adjustments, list size, family graph and directed binary suggestion targets. The off system has no access to the answer key to suppress the seed. Nine titles would need clarification in the stricter studio. These are resolved-reference development results.

| Metric | Off | On | Paired difference with 95% interval |
| --- | ---: | ---: | ---: |
| nDCG@10 | 0.01997 | 0.21942 | +0.19946 [0.18464, 0.21446] |
| Recall@10 | 1.62% | 19.39% | +17.78 pp [16.16, 19.41] |
| Recall@100 | 9.54% | 59.03% | +49.49 pp [47.33, 51.68] |
| No supported hit in 100 | 586 | 112 | −474 |
| Seed family in first ten | 151 | 0 | −151 |

The paired bootstrap uses 10,000 draws over distinct reference families with seed 42. On won 597 nDCG comparisons, lost 26 and tied 377. The supervisor independently reconstructed all 200,000 positions and labels. On matched every prior Hybrid ID. The existing parser and new interpreter gave identical reference plans. This gain comes from using the resolved reference, including the additional catalog information it provides. It cannot be attributed to the new rewrite rules. Keep the separate 119 vote-weighted study out of these comparisons.

### Discovery

Use the full pinned discovery catalog for every arm. This is a discovery-only retrieval test with the request type fixed by the study. Off bypasses the parser entirely. It cannot demonstrate routing accuracy. The [prior routing study](query-rewrite.md) compares the old and experimental parsers separately.

| Variant | Format violations | Excluded tags | Missing synopsis in first five on 48 implicit requests |
| --- | ---: | ---: | ---: |
| Off, raw MiniLM | 589/720 | 404/720 | 58/240 |
| Structured intent, no hint | 0/719 | 0/719 | 57/240 |
| On, structured intent and semantic hint when available | 0/719 | 0/719 | 67/240 |
| On plus synopsis requirement for requests without metadata | 0/719 | 0/719 | 2/240 |

A complete first page with five mechanically compliant choices occurred for 13 of 288 constrained requests with understanding off and 286 of 288 with understanding on. One format request and one exclusion request returned four choices each. Across all 1,152 topic requests three lists underfilled with understanding on. No first-five slots had unknown durations. In the full raw format pools, 50 slots had unknown durations. The three interpreted variants returned no confirmed violations or unknowns across 13,810 format and 14,304 exclusion slots. Missing tags cannot prove a theme is absent.

The on and off lists differed for 546 of 1,152 topic requests and ten of 48 implicit requests. Removing just the hint changed four topic lists and nine implicit lists. Structured filtering explains the constraint gains. Adding the synopsis requirement separately changed 834 topic and 45 implicit lists. The existing studio already parses some filters and has a [different baseline](anime-benchmarks.md#discovery-and-routing).

**Why overlap can be misleading.** Across 24 pairs of direct and conversational requests, the total number of shared top-five work IDs rose from 11 with structured intent alone to 19 with hints. Nine of the 19 had no synopsis. For comfort, the first five went from zero shared works to two. For excitement, they went from one to three. All five shared positions in those two examples lacked both a synopsis and genre fields. The [vector builder](../src/tsugimi/vectors.py) used fallback tags. Both shared comfort results had action and adventure tags. With the synopsis rule, comfort shared zero and excitement shared three. We need independent, blinded fit judgments before concluding that a reader gets better recommendations. No discovery nDCG or recall is available.

Independent review checked every discovery record across all four arms for scope, duplicate families, alignment and constraint outcomes. Direct rescoring reproduced all 48 implicit and 57 sampled topic requests. The evidence arm matched all previously recorded experimental lists. These synthetic development cases informed the rules. Measure generalization on newly frozen requests.

### Local language models

Neither candidate passed [generation controls](ranker-architecture.md#local-discovery-hint-control). Both stopped before expansion. The on results above use deterministic hints. Keep the controls and add fresh paraphrases and distractors before any new prompt comparison. Do not teach the model the benchmark prompts or repair outputs after scoring.

## Reproduction

Use the [private research checkout](anime-benchmarks.md#reproduce-locally) with the title splits and Hybrid replay already built. Start with fresh output directories for pilot and full. The full runs require identical pilot results. Use the report command for an existing discovery run. Keep the per-query artifacts local.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m training.reference_ablation pilot
"$py" -m training.reference_ablation full
"$py" -m training.understanding_bench pilot
"$py" -m training.understanding_bench full
"$py" -m training.understanding_bench report
```

For subsequent retrieval changes retain raw and interpreted arms on matched inputs. Report the old production or experimental baseline separately when it already uses structured information. Re-run first on the five title and twelve discovery probes, including target flips and hard-filter checks. Inspect the ordered outputs and repeat the independent eligibility audit before scoring at scale.
