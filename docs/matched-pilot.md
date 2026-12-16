# Supervised ranking pilot · 2026-12-15

This pilot is historical. Review the [decoder failure](#decoder-acceptance) before considering new runs. See [current ranking design](ranking-heads.md#experimental-default).

M2 · C5, C10–C13 · [Design](matched-ranking-plan.md) · [Original inventory and input audit](matched-verification.md)

## What the runs can establish

This is an end-to-end engineering check. It measures whether a complete, regraded training batch fits the local GPU, whether the intended factors change and whether a released model and its adapter can score identical candidate pools. Keep these checkpoints out of production and out of subsequent warm starts. The four-query pilot cannot establish relevance gains. No test-set scores have been computed.

| Stage | Evidence |
|---|---|
| Intent generation | 16,000 train, 2,000 validation, 2,000 test. In each split 40% single reference, 20% multiple, 15% genre, 15% thematic, 10% constraints. |
| Verification pilot | Four single-reference train requests, four disjoint quartets per request, two presentations per quartet. One candidate per rank band 1–10, 11–30, 31–60, 61–100. |
| Teacher | Two fresh isolated GPT-6.3 Astra Codex agents and one independent adjudicator. 32 initial ballots plus one adjudication. Of 16 quartets, 15 met the agreement rule, including 13 with identical order among those 15. The third decision replaced the conflicting ballots for index 7. |
| Fit | 16 groups, 32 prompts, 62 order likelihoods per model. Both accepted orders are mapped into each presentation. Each group carries equal weight. The adjudicated group has one accepted order. |
| Diagnostics | Frozen historical hybrid pools with 100 candidates. Each model sees 100 balanced quartets per request using schedule zero. Borda aggregation returns an order over all 100. No joint 100-way inference claim. |

The split generator partitions families before creating pairs and keeps associated constraint prompts in the same split as their genre anchors. The reviewer rebuilt it in reversed catalog order, checked all quotas and confirmed exclusion of 119 diagnostic seed families. The primary source is templated catalog queries. Of 8,000 single references, 1,111 are specials. Seven of 4,000 pairs have no common genre. Structured intent and normalized text checks do not catch every semantic paraphrase. The nominal test split must still pass semantic duplicate and independent judgment checks before sealing.

## GPU measurements

The [original pilot](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/matched-pilot.md) records infrastructure measurements. The readout failed the [decoder checks](#decoder-acceptance). Retain the commands below for historical verification only.

## Two separate candidate selectors

The verification batch uses the existing metadata selector, a conservative change after the judge found that the old hybrid vectors embed descriptions. The expanded training release uses a new hybrid selector. Neither pilot weights nor ballots transfer to this release.

For reference queries, combine .65 sparse genre/tag cosine, .35 MiniLM cosine and the existing bounded prior. Average similarities across references. For requests without a reference, use .65 times the fraction of requested facets present plus .35 cosine against the requested terms and the same prior. Excluded terms are hard filters. Partial positive matches remain possible so training can include near misses. This is an offline candidate generator with structured intent inputs. Do not report it as a matched reranker. Dense document inputs are title, genres and tags. A 512-token overflow triggered explicit text chunking, length checks and pooling of normalized vectors. MiniLM runs locally on CPU via ONNX. The students run on CUDA.

The first pool implementation could select an upcoming work over an available sibling. That output was quarantined. V2 checks eligible released families before preview selection. It blocks seed families, keeps one item per family and admits at most one upcoming work per ten slots starting at position six. A separate judge tested 100 randomized catalogs.

## Replay with private inputs

Use the pinned research snapshot, semantic dependencies, cached local weights and the environment from [listwise training](list-mle.md). Use fresh output paths. The original input files, any teacher outputs and trained weights belong under ignored .tsugimi. The minimal public checkout can run synthetic tests.

```sh
python -m evals.retrieval.matched_generate --out .tsugimi/matched-intents-v1
python -m evals.retrieval.matched_pilot .tsugimi/matched-intents-v1 .tsugimi/matched-pilot-v1
OPENBLAS_NUM_THREADS=2 python -m evals.retrieval.matched_pool .tsugimi/matched-intents-v1 .tsugimi/matched-pools-v2
python -m evals.retrieval.matched_shard .tsugimi/matched-intents-v1 .tsugimi/matched-pools-v2 .tsugimi/shard-0000 --offset 0 --count 4
```

For each shard, give each isolated teacher only its corresponding JSONL file. Preserve every field. Apply the embedded rubric to each line independently. Write a.answers and b.answers as JSON objects indexed by zero-based line number. Each ballot includes the UTF-8 line digest without newline, a best-first permutation of A–D, and per-slot maps for grades, confidence and evidence. Each evidence item maps a populated candidate field to a short reason. See validate_ballot in evals/retrieval/matched.py. Use an explicit abstention if necessary. Adjudicate only disagreements via the same indices of c.jsonl. Preserve external agent completion hashes and session identities. The receipt.json schema is:

```json
{"model":"gpt-6.3-astra","protocol":"matched-teacher-v1","manifest":"<manifest SHA-256>","sessions":{"a":"<session>","b":"<different session>"},"answers":{"a":"<a.answers SHA-256>","b":"<b.answers SHA-256>"}}
```

Add c to both maps after adjudication. Validate scaled shards with `python -m evals.retrieval.matched_labels .tsugimi/matched-intents-v1 .tsugimi/matched-pools-v2 .tsugimi/shard-0000`. This replays the inputs and reports disputes. The one-step trainer accepts the pilot release only. Do not relabel a hybrid shard as a pilot.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
py=.cache/student-env/bin/python
"$py" -m pytest -q tests/test_matched_gpu_contract.py
for model in q35 light-lw; do
  case "$model" in q35) key=q ;; light-lw) key=l ;; esac
  "$py" -m training.matched_fit "$model" .tsugimi/matched-pilot-v1 ".tsugimi/match-$key-pre1" --preflight || exit 1
  "$py" -m training.matched_fit "$model" .tsugimi/matched-pilot-v1 ".tsugimi/match-$key-fit1" || exit 1
  "$py" -m training.matched_predict "$model" .tsugimi/matched-v1 ".tsugimi/match-$key-fit1" ".tsugimi/pred-$key.json" || exit 1
done
unset PYTHONPATH
python -m evals.retrieval.matched_score .tsugimi/pred-q.json
python -m evals.retrieval.matched_score .tsugimi/pred-l.json
```

## Expanded retrieval audit

The V2 pool SHA-256 is `5fab83a3de3330354dbd64eeabc298076cc4a6aa75a5f7a47cce74744d0ce643`. The supervisor checked all 1,600,000 candidate positions, unique families and exclusions. Released-sibling preference changed 5,028 lists relative to the rejected build. Across V2 there are 31,518 preview positions and no preview floor violations. The earlier build completed while its source was changing and its manifest was quarantined. Only the V2 snapshot may be used.

Five requests have no exact catalog match. The query generator counts genres. Retrieval applies exclusions across genres and tags. A forbidden genre can occur as a tag. Offsets 277, 1280, 1882, 13849 and 14739 are reserved for no-match testing. The exporter rejects these and any retrieval miss, with 15,995 remaining training requests eligible at the pool level. Presence of a positive in the pool does not ensure a sampled quartet contains it. Treat all-irrelevant or all-tied judgments separately before scaled fitting.

For a mixed-intent integration check, use the first contiguous five queries with one example of each type, offset 57 and count 5. These come from a separate release from the verification pilot. Do not merge their judgments into the metadata-only pilot.

## Mixed-intent supervision and review

Two fresh isolated GPT-6.3 Astra agents graded 20 quartets in the mixed slice (40 ballots). All 20 agreed on the winner and met the grade-gap rule. Eighteen agreed on the entire permutation. The reviewer compared both receipts, replayed each presentation and independently aligned the ballots. The 20 groups are labeled, separate from the 16 groups used for the pilot fit.

The original sampler missed all exact matches for 55 eligible requests. Before collecting further labels, the exporter replaces one sampled item in that case with the highest ranked exact match from the same rank band. It applies the same replacement to all three views. Inclusion uses normalized genre/tag matching. This guarantees at least one positive across the four groups for each eligible facet query. The mixed sample replays unchanged. This sampling choice must stay out of evaluation.

After the two fits, `scripts/matched-diagnostics` runs or resumes both prediction arms sequentially. It writes scores-q.json, scores-l.json and matching review files under .tsugimi. A review is successful only after the fit source, teacher receipt, adapter and inputs have been verified, all 300 orders per arm have been validated and aggregate scores have been recomputed. This verifies the scoring path without rerunning GPU inference. The independent review rejected an injected .001 nDCG change. Preserve review hashes alongside any claims. The optional model contract suite exercises the training and prediction code on CPU.

The scaled release has 15,995 potentially usable intents before judgment quality, context and abstention checks. At four groups and two ballots per query, collecting all labels would take 127,960 initial judgments before adjudication. A four-query step does not measure the time or quality of a full training run. Validate high-length cases, inspect evidence and agreement by intent, exclude unresolved and uninformative groups, and implement checkpointed multi-step fitting with validation before scaling. The current runner deliberately executes a single step.

## Decoder acceptance

M2 C10–C13. Treat the archived Qwen A–D results as measurements of a specific failed readout. Do not use them to infer the quality of the underlying model or justify a larger fit. The underlying catalog, query splits, candidate pools and validated ballots retain their original provenance. An incomplete answer that ranks the seed and drops a candidate is invalid. Appending the missing candidate creates an imputed score, which must never be reported as measured quality.

On the first Attack on Titan group the full LM head assigned 0.128% combined probability to the four label tokens and preferred “Based”. The restricted head reproduced the four logits exactly. The natural response included the reference and omitted A. Both the label readout and free generation thus require separate checks. The LightOn autoregressive decoder has its own output contract and needs the same semantic tests before a quality claim.

Use the GPU environment above and run `"$py" -m training.matched_generate .tsugimi/qwen-direct-v2.json` with a fresh destination. The diagnostic preserves card fields, presents the request first, separates references from candidates, explicitly labels each title and asks for a complete comma-separated permutation. It performs greedy generation and records raw IDs, completions and remapped positions. It changes both rendering and decoding, so it cannot isolate a single causal effect. An earlier probe used the model's default end-of-text token and retained the chat terminator in the answer. The saved implementation explicitly stops on the tokenizer's end-of-message token. Parsing rejects incomplete, duplicated, truncated or extraneous answers.

Require valid orders, correct winners when the requested title changes and stable title winners when only positions change. The diagnostic exits nonzero on failure and saves the evidence. These are prerequisites for a larger evaluation. They do not certify ranking quality. Next run a blinded evaluation using independent grades once a decoder passes. Keep unchanged evidence and regenerate supervision for any changed evidence tier.

**Result — fail.** Released Qwen3.5-0.8B produced 18 complete permutations out of 20 presentations. On the eight synthetic presentations (seven distinct prompts), two lone A answers were invalid and the other six chose the wrong winner. All 12 catalog presentations, covering three groups across four rotations, produced A,B,C,D. Every rotation therefore changed which title won. Do not scale this format. Next test a separate relevance score per candidate conditioned on the full query and references, with shared inputs, position controls and a group-level loss. Report that separate scorer apart from joint list generation. Compare a native listwise model on the exact same controls.
