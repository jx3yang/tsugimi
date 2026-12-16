# Offline query interpretation checks

M2 · C5 and C9 · Check the predicted request before retrieval. This is a deterministic structural check, with no human judgments or model grading. Only the query text goes to the resolver. Expected IDs and constraints remain on the evaluation side.

Use the pinned [synthetic suite and catalog](benchmark-generation.md) in a local research checkout.

```sh
.venv/bin/python -m evals.retrieval.intent_eval .tsugimi/research.sqlite .tsugimi/benchmark.jsonl --stress
.venv/bin/python -m evals.retrieval.intent_eval .tsugimi/research.sqlite .tsugimi/benchmark.jsonl --resolver experiment --stress
```

The default calls the intent parser. The experimental option calls the in-memory `resolve_reference` function with `search=False`. It measures the resolver stage only, including direct lookup parsing. It omits external snapshot fallback, suggestions, downstream retries, discovery expansion, filtering of hits and ranking. Use the [retrieval checks](benchmark-generation.md#run-the-structural-checks) and [actual CLI](../README.md#experimental-anime-ranking) separately. The function `evaluate(cases, family, resolve)` also accepts a text-only resolver returning an Intent or an explicit unsupported result of None.

## Scoring

- Six generator slices cover lookup, similarity with one, two or three titles, and discovery with or without exclusions. Reject duplicate queries and IDs, non-smoke splits and missing reference IDs. Verify both printed input digests before comparing reports.
- Correct requires the expected mode, exact reference IDs, positive and negative sets, and no extra logical operators. Order is immaterial. A wrong routing decision or wrong assignment is a failure. Unresolved, ambiguous or partial requests count as abstentions, also failures. The report includes up to ten example source IDs per failure category.
- Coverage is the attempted fraction. Accuracy uses all attempted cases including abstentions. Explicit skips stay in the total and are excluded from accuracy. Compare only runs with the same eligible cases and report wrong and abstained counts separately. Missing denominators produce null.
- Seed and family accuracy check exact ID sets and inferred family multisets separately on reference queries. A different season can pass only the family check. Family identities use the same inferred graph as retrieval. Include and exclude accuracy check equality of the individual tag sets, including expected empty sets.

## Why add a stress slice

The generator deliberately favors printable titles with unique aliases. On revision 8acbb91 both clean parser and experimental resolver matched all 10,000 expected requests. This says little about abbreviations, ambiguous references, mood queries or natural language in general.

`--stress` separately mutates each single-title request by deleting the middle character of the first longest ASCII word of five or more letters in the title. Keep the original reference as the target. Skip titles without an eligible word, collisions with exact normalized aliases and repeated normalized mutations. Punctuation variants and other possible interpretations can still collide. Inspect wrong assignments before concluding a change helps readers.

The baseline parser on the pinned fixture returned 3 correct, 52 wrong, 2,268 abstentions and 177 skips out of 2,500 source cases. The remaining 2,323 cases form the accuracy denominator. These are synthetic development probes. Do not train on their expected IDs, treat an abstention as a correct answer or use these scores as relevance or release evidence.
