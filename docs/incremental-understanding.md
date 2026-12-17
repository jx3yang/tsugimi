# Incremental value of query understanding

M2 · C5, C9–C13 · 2026-12-16 · Evaluate the proposed layer against the current studio. Use the same pinned Hybrid catalog, family policy, tuned Jina projectors and three fusion networks. No fitting, promotion, or new data eligibility rule. Keep code in training/ with synthetic tests. The earlier raw embedding experiment is an extreme diagnostic.

Predeclare the 1,200 discovery requests and the 1,000 reference routing checks. The incumbent is the actual tuned studio path including existing parsing, mood expansion and reference resolution. The treatment uses the new interpreter and optional semantic hint during retrieval, leaving the original request as discovery text for Jina. Explicit format filters may change candidates. Do not enable the separate synopsis requirement. Check the incremental effect of the hint by removing just that hint on affected queries. Hold all other model inputs and weights fixed where applicable. Never reuse logits after a candidate or query change.

Primary mechanical endpoint is the fraction of the 288 constrained queries returning five compliant final results. Count unknowns, errors and missing slots separately. Retain routing failures. Measure top-five changes, with overlap as a diagnostic only. For identical complete ranking inputs the deterministic paired delta is zero. Score the remaining distinct inputs and verify parity on controls. No subjective relevance claim or use of the contaminated 1,000-title set for tuned quality. Verify live CLI, native input and output and independent replay on an idiom, strict filter, ambiguous reference and unchanged control before scaling.

## Results

**Prioritize explicit format and runtime filters.** Across 1,200 discovery requests the primary endpoint applies to the 288 with checkable constraints. A complete page requires all five final results to satisfy the request using known catalog evidence.

| Complete pages | Studio | Structured | On |
| --- | ---: | ---: | ---: |
| Format or runtime | 4/144 | 143/144 | 143/144 |
| Exclusions | 143/144 | 143/144 | 143/144 |
| Combined | 147/288 (51.04%) | 286/288 (99.31%) | 286/288 (99.31%) |

The paired improvement was **48.26 percentage points** (95% interval +46.53 to +49.65). Resample the 144 scenarios with their format and exclusion variants together, 10,000 draws with seed 42. There were 139 wins, five ties and zero losses by scenario. This interval reflects variation within the development suite. The mix of requests does not estimate live traffic.

Of 720 baseline format slots, 536 violated the request and four lacked evidence. Both proposed arms returned 719 valid choices and one missing slot. For exclusions all arms returned 719 valid choices and one missing slot. Catalog tags can be incomplete. Adding only the format and runtime predicate to the existing retrieval path reproduced all 13,810 proposed candidate positions and downstream inputs for these 144 requests. The optional hint added zero compliance gains.

**Title requests.** On all 119 historical development queries the proposed parser produced the same reference plan. Fresh Hybrid retrieval reproduced all 11,900 archived positions. Reusing the verified tuned scores gives both arms **0.5873 nDCG@10, 45.21% Recall@10 and 69.04% Recall@100**. This is an identity check. It says nothing about unseen misspellings or ambiguous requests. Across 1,000 additional title checks, 991 resolved identically and nine still required clarification under the studio guard. Training overlap precludes a clean expanded relevance estimate.

**Implicit requests.** The studio handled 45 of 48 as discovery. Two returned errors and one treated “family” as a title. Structured handling routed all 48 to discovery. The full proposal changed ten top-five sets compared with the studio. All displayed items had plot text, including all 230 baseline slots and all 240 slots in each proposed arm.

| Across 24 pairs of direct and conversational phrasings | Studio | Structured | On |
| --- | ---: | ---: | ---: |
| Shared first-five work IDs, summed across pairs | 9 | 10 | 15 |
| Queries returning no results | 2 | 0 | 0 |

The semantic hints are four hand-written phrase groups embedded with MiniLM. No generative model supplied a rewrite or judged quality. A “heart racing” request stopped returning five titles tagged Racing. That change is plausible, but the pair overlap could also increase if both phrasings returned the same poor suggestions. These synthetic cases informed the rules. Freeze fresh paraphrases and counterexamples such as literal racing requests. Blind the order and source of pooled results, grade mood fit against the original text with an independently calibrated judge, and report model judgments separately from community metrics. Keep mood hints experimental until then.

## What changes between the arms

| Arm | Query processing | Candidate generation and final ranking |
| --- | --- | --- |
| Studio | Current title resolver, facets and existing calm-term expansion | Hybrid top 100 → tuned Jina v3.5 and three-network fusion |
| Structured | Proposed routing, idiom handling and explicit constraints, no semantic hint | Same |
| On | Structured plus the proposed retrieval hint when applicable | Same |

For the product decision compare **studio to on**. To isolate the proposed semantic hint compare **structured to on**. The earlier [raw MiniLM comparison](understanding-benchmark.md) removes functionality the studio already has. Keep it as a diagnostic. It cannot measure the incremental value of a change to the studio.

The retriever uses the same catalog embeddings, candidate scoring formula and franchise policy. Apply the requested format and duration before selecting the top 100. Feeding the new hint into MiniLM can change the shortlist. Rerank the arm's own ordered list, since the native Jina passage states depend on the full context. A fixed candidate list would hide retrieval changes. For an experiment changing only the reranker, freeze the ordered candidates instead.

All three arms use the same [GPU scoring function](../training/tuned.py), [model weights and fusion recipe](semantic-tuning.md). Jina receives the existing studio prompt on the baseline and the original user text on the proposed path. Discovery metadata coverage is computed from each arm's actual parsed request. Direct audience overlap is missing for a virtual discovery seed. Do not attach an inferred title or supply expected filters to the model. The report uses benchmark expectations only after retrieval.

## Verification and reuse

The supervisor independently reproduced 600 ranked positions on the controls and checked the full run against reconstructed inputs. Of 1,200 discovery requests, 1,041 had identical inputs across all three arms. The run scored 198 requests (363 distinct list evaluations across arms within requests) and certified 1,002 unchanged comparisons. The proposal changed 158 ordered first pages and 157 first-page sets. One exclusion request swapped candidates at positions 50 and 51 during retrieval without affecting the first page. The hint alone changed 13 first-page sets, nine implicit and four mood requests.

The [runner](../training/incremental.py) pins the upstream snapshots, validates query IDs and text, and compares each model input including candidate order, virtual reference description and requested facets. For incorrect routing, run the original reference path with its real catalog fallback. Keep wrong references and empty results in the denominator. The runner fails on an unexpected resolution error. The studio's ambiguity check stays in front of the reference path.

All 48 implicit requests and the unchanged control go through the GPU. Elsewhere, identical inputs imply identical results for these frozen deterministic models. The [report](../training/incremental_report.py) rejects skipped comparisons if the arms differ or any candidate might violate an expected constraint. In a compliant pool the number of valid first-five choices depends only on the list length. This shortcut cannot supply individual ranked examples or subjective scores for skipped requests.

For titles, compare the interpreted reference to the existing checked resolver. Only reuse a cached tuned score if both plans agree, fresh Hybrid retrieval reproduces the seed and candidate order and the frozen input and score hashes match. The historical 119 cases supply development metrics. The larger 1,000-query dataset is a routing check because of [training overlap](anime-benchmarks.md#single-title-retrieval).

## Reproduction

Use a private research checkout with the pinned assets and prior retrieval outputs. Keep generated lists and raw scores outside Git. If rebuilding the upstream files start in a fresh data root. Generate the [title split](anime-benchmarks.md#reproduce-locally), then run the two discovery replays and the [understanding pilot and full run](understanding-benchmark.md#reproduction). The runner verifies file digests. Existing outputs can be reused.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
mkdir -p .tsugimi/anime-pilot-v1
.venv/bin/python -m training.discovery_replay .tsugimi/implicit-eval-v1.jsonl --implicit
.venv/bin/python -m training.discovery_replay .tsugimi/anime-pilot-v1/full.jsonl
.venv/bin/python -m training.understanding_bench pilot
.venv/bin/python -m training.understanding_bench full
```

For a fresh tuned run, record the current studio controls and run the GPU pilot. Verify the controls independently before running full. Pilot and full write exclusively. For an existing run execute just the last report command.

```sh
umask 077
mkdir -p .tsugimi/incremental-v1
scripts/experiment --method tuned --json --k 100 \
  "what'll get my heart racing?" "I want action anime, TV series only" \
  "rough day, need something to unwind with" "Can you recommend action anime?" \
  > .tsugimi/incremental-v1/cli.json
(
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
  .cache/student-env/bin/python -m training.incremental pilot
  # After independent reproduction
  .cache/student-env/bin/python -m training.incremental full
)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m training.incremental_report
```
