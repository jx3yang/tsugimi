# Matched evidence verification · 2026-12-15

This audit describes the initial frozen inventory. Later [pilot labels and controls](matched-pilot.md) are separate from the fusion data. See [current ranking design](ranking-heads.md#experimental-default).

M2 · C5 and C10–C13 · [Design and training recipes](matched-ranking-plan.md)

## Reproduce the offline checks

From the repo root in the semantic environment, use the private research snapshot and historical ranking and request artifacts. The builder verifies the catalog, fit-v2 rankings and arms-v1 teacher mapping against their original manifest. The inventory verifies the teacher-export-v6 request digest and catalog. The public checkout can exercise the contracts with synthetic tests. Never commit the private files.

```sh
python -m pytest -q tests/test_matched*.py
python -m evals.retrieval.matched_inventory
# First build only, choose a fresh destination
python -m evals.retrieval.matched .tsugimi/matched-v1
# Rebuild in a temporary directory and check every file before auditing
python -m evals.retrieval.matched_audit .tsugimi/matched-v1 --tokenizers jina35 qwen4r q35 light-lw
```

The tokenizer option reads tokenizer.json from each named .cache subdirectory. Omit it for a structural check only. Rerun with pinned tokenizer digests and actual model wrappers before accepting a model. The 32,768-token raw payload limit is a preliminary check. Each final context budget must also cover wrapper and output tokens.

## Diagnostic inputs

The 119 historical queries supply one reference each and frozen hybrid top 100 IDs. The pool reflects the historical retriever. Scoring inputs exclude synopsis, embeddings, old scores, old judgments, private keys and retrieval positions. The cards use the 2026-12-14 snapshot and preserve missing values. Two schedules give 23,800 four-card presentations, 95,200 candidate appearances and 3,109 distinct catalog IDs including references. SHA-256 of inputs.jsonl is `bf2ea0b9fe9003dadd0d44e8d6023c6f5fe4480bdcf217f4e7a39d0adce559f6`.

The independent rebuild matched byte for byte. All four raw tokenizers round-tripped every payload without truncation. Maximum input lengths before adding model wrappers were as follows.

| Tokenizer cache | Tokens | SHA-256 of tokenizer.json |
|---|---:|---|
| jina35 | 6055 | `4e95945ab0cef486709f760b81efcc7a6e75747f9165d13ead29159737455803` |
| qwen4r | 6055 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| q35 | 5930 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| light-lw | 5930 | `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4` |

All 3,109 cards lack separately identified English titles, themes and popularity. Aliases and tags remain available. Other missing counts are studios 108, ratings 94, genres 52, year 44, episodes 30 and format 2. Do not claim an effect for unavailable features. Any enrichment requires a new shared release before grading.

The schedules change opponents. The teacher agreement check instead permutes the **same quartet** and maps decisions back by card content. It rejects non-distinct cards. An abstention yields no label. A disputed winner or grade gap of at least two requires a third independent ballot. Only the adjudicator's decision is then used. Validation checks that cited fields exist and carry values. It cannot establish whether the reasoning is true.

## Archived intent inventory

This dry run uses only request text, reference families and inclusion or exclusion terms. It discards old pairs and candidate lists. Normalized query equality is an initial duplicate check. Semantic paraphrase clustering remains open. Diagnostic-linked components are conservatively excluded from all splits. The deterministic greedy allocator can underfill quotas.

| Intent | Available | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Single reference | 898 | 655 | 0 | 0 |
| Multiple references | 5,955 | 2 | 0 | 0 |
| Genre only | 0 | 0 | 0 | 0 |
| Thematic | 0 | 0 | 0 | 0 |
| Constraints | 3,966 | 1,600 | 200 | 200 |
| Total | 10,819 | 2,257 | 200 | 200 |

Of 8,162 unassigned queries, 6,196 form one connected component through shared franchises. It contains 243 single-reference and 5,953 multiple-reference requests. Even the largest split allows only 3,200 multiple-reference requests. The other 1,966 omissions exceed constraint quotas. The allocator breaks equal relative capacity ties in favor of train, which also concentrates the small remaining supply of reference intents there.

No split was sealed and no new matched labels existed at this audit stage. Partition reference families before generating new combinations within each partition. Add single-reference, genre and thematic requests. Check actual intent diversity, semantic duplicates and attainable quotas before grading. Do not fill the gap with paraphrases or leak families across partitions.

## Independent review

The supervisor's seven tests in 4f36479 passed on integrated 51ef894. The catalog and teacher worker passed missing-value, leakage, permutation and dispute checks. The grouping and split worker passed coverage, connectivity, Borda, tie and transitive exclusion checks. A separate synthetic fixture met all quotas. The integrator initially allowed citations to absent fields and a direct audit could accept swapped slots. Both cases now fail closed, including swaps with a recomputed file digest. The reviewer independently compared all 119 lists with the frozen source, checked titles against SQL and verified every payload hash and slot assignment.

The genre and tag overlap control exercises aggregation only. No model performance, recall or nDCG claim follows from this verification. Require model-specific input parity, verified teacher identity, fresh labels and independent judgments before reporting matched results.

The reviewer also rebuilt the franchise graph independently and confirmed the 6,196-request component, zero diagnostic family overlap and all placement totals. CI on 225d0fa exposed a type-check dependency on the optional tokenizer package. Loading it dynamically only for tokenizer checks restored the minimal Python 3.12 build (400 passed, 12 skipped). The Python 3.14 semantic build passed 426 tests.
