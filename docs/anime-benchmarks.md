# Anime benchmarks and retraining plan

M2 · C5, C9–C13 · 2026-12-16 · Development data. The task is to measure retrieval for 1,000 distinct references and exercise more than 1,000 discovery requests across a shared taxonomy. Keep serving, demo, model weights and the historical [119 vote-weighted lists](../README.md#benchmark) unchanged. All new experiments live in training, evals/retrieval and their tests. Inputs and outputs derived from private snapshots stay local.

## Two axes

**Anime content** is multi-label. Keep all matching genres. For sampling title queries, assign each reference to its least frequent matching category in the eligible population, breaking ties alphabetically. A title can be both fantasy and adventure. In discovery, category records why a premise was sampled. Never pass it to retrieval, the router or judges. A query about witches does not necessarily require the fantasy tag.

**Viewer intent** determines what evidence helps. Title similarity needs a resolved reference. Discovery requests vary the premise, mood, theme, protagonist, relationship, pacing, exclusion or format/runtime. Mixed requests combine aspects of one or more references with preferences. Explicit constraints apply across routes. Track anime format, audience support and missing descriptions separately from both axes.

| Content | Title train | Title eval | Example discovery topic |
| --- | ---: | ---: | --- |
| Action | 48 | 69 | Combat |
| Adventure | 77 | 117 | Exploration |
| Comedy | 67 | 105 | Misunderstandings |
| Drama | 65 | 94 | Loss of confidence |
| Fantasy | 25 | 42 | Running a potion shop |
| Horror | 16 | 25 | A haunted school |
| Mystery | 52 | 73 | A cold case |
| Romance | 116 | 146 | Dating in college |
| Sci-fi | 102 | 155 | Uploading memories |
| Slice of life | 43 | 60 | Camping |
| Sports | 39 | 50 | Figure skating |
| Supernatural | 49 | 64 | Swapping bodies |
| **Total** | **699** | **1,000** | |

Every category also has **48 discovery training prompts and 96 evaluation prompts**. The [generator](../evals/retrieval/discovery_suite.py) assigns six train and twelve evaluation scenarios per category before applying eight intent variants. That gives 576 train and 1,152 evaluation prompts. Treat the 144 evaluation scenarios as clusters. For example, a premise alone and the same premise with a runtime limit are two different tasks with related outcomes. Wording and modifiers repeat across splits. Synthetic prompts cover design cases, including potentially unsatisfiable combinations. They do not estimate real traffic. The [24 authored pilot requests](anime-evaluation.md) are a separate diagnostic.

## Single-title retrieval

The [builder](../training/anime_titles.py) starts from the pinned [research index](mal-bulk.md), [audience graph](cf-fusion.md), [supervision splits](supervision.md) and [2025 directed suggestions](suggestions.md). The suggestions supply binary positives. They provide neither votes nor verified negatives. Keep the noncommercial research source isolated. Compare methods only on this same population.

1. Remove 1,719 historically reserved families from seeds, targets and candidates. Keep TV including short episodes, streaming releases of at least 15 minutes and movies of at least 60 minutes. Reject flagged promos, compilations and recaps. This duration and tag proxy can misclassify works. There are 5,911 eligible works. Retain the full index for alias lookup and feature statistics.
2. Require a synopsis, matching genre, at least one eligible suggestion outside the seed family and the correct ID from the base parser. This excludes 27 otherwise eligible works at parsing. Choose the smallest qualifying ID per inferred family. Split 1,935 families proportionally by content and fan count with largest remainders and deterministic family hashes. The 1,000 evaluation queries cover 830 TV, 103 films and 67 streaming releases.
3. Removing evaluation targets leaves 811 training references. Independent review found 32 direct related-title links across that initial split, including sequels. Quarantine another 532 families linked to a held or reserved family in either direction through catalog URLs. Apply the resulting 3,251-family ban to training seeds, gains and entire candidate contexts before attention. This protects known one-hop links. Incomplete metadata and more distant relations remain risks.
4. Freeze labels and membership before retrieval. Use the existing Hybrid scorer on 100 distinct eligible families per reference. Exclude the reference family, keep misses, give each suggested family unit gain and normalize nDCG against up to ten known positives. Recall divides by all known eligible positives for each query. Average queries equally. Nine references are ambiguous to the stricter CLI resolver. These results assume a resolved ID. Do not claim end-to-end accuracy.

| Hybrid on resolved IDs | Queries | nDCG@10 | Recall@10 | Recall@100 | No hit in 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 1,000 | 0.2194 | 19.39% | 59.03% | 112 |
| At least 1,000 fans | 344 | 0.3172 | 16.93% | 57.03% | 5 |
| 100–999 | 307 | 0.1862 | 19.95% | 57.98% | 27 |
| 1–99 | 228 | 0.1627 | 21.34% | 59.53% | 52 |
| Missing or zero | 121 | 0.1326 | 21.32% | 66.43% | 28 |

There are 9,137 known targets, 189 queries with one positive and 527 with at least five. Sparse labels can make recall high even in a group with frequent complete misses. Prioritize improving retrieval for low-support titles. Reranking the same 100 cannot recover any of the 112 misses.

**Existing fitted checkpoints are contaminated for this split.** Of the 1,000 references, 996 occurred among the legacy 6,400 training intents, 315 as supervised seeds and 965 in model training candidate contexts including folds. Counts overlap. No existing tuned comparison is valid here. The new 699 train references have 3,128 known targets. Of 69,900 training positions, 1,999 match. Only 600 lists have a hit and 599 have a hit with synopsis evidence. Preserve the others for retrieval analysis. The [supervisor](../evals/retrieval/swarm_audit_anime.py) independently rebuilt labels, bans, candidate positions, gains and metrics using the same production family graph and ranking function.

See the [paired on/off benchmark](understanding-benchmark.md) for raw text versus resolved title results and the discovery controls.

## Discovery and routing

The [mechanical replay](../training/discovery_replay.py) ran the current discovery retrieval path on all 1,152 queries, before reranking. It keeps the live catalog to expose wrong formats. The optimized encoder path matched all 800 ordered IDs in the eight-query native pilot. The full replay returned 113,911 slots, with 1,150 requests returning at least five results. Two workplace romance requests returned three and four.

- All 144 format requests had at least one first-five violation. Of 720 positions, 542 were the wrong format and another 51 failed duration. There were no unknown durations among matching formats. For 62 requests all five failed. Checking the entire shortlist against expected constraints found five eligible options for 141 requests, three for two requests and one for the remaining request. This is an oracle coverage diagnostic. The live parser does not have those expected fields.
- In 144 exclusion requests, zero of 719 returned first-five items had the prohibited catalog tag. One slot was unfilled. Missing tags cannot establish absence from the story.
- For mood and other subjective preferences, use [blind review and Useful@5](anime-evaluation.md). No human labels or calibrated judge scores exist. Do not turn matching tags into relevance or report subjective recall.

The [routing probe](../evals/retrieval/anime_routes.py) compares exact sets of inferred reference families. It does not measure whether the requested aspect was understood. The parser alone returned the expected family sets for all generated queries by design. On the 24 authored requests it got 18 correct, three wrong and three unresolved. The [tuned runner](../training/anime_pilot.py) returned 21 lists and three errors. It treated the Death Note battle-of-wits paraphrase as discovery and lost one or both references in two blended searches.

An experimental scan for multiword aliases after cues such as “of” recovered all three wrong pilot assignments, leaving three unresolved. On the frozen 1,152 discovery strings it introduced 14 false references and two abstentions. It also abstained on four title cases. These parser probes omit the CLI ambiguity guard. Reject broad substring recovery. Keep cases such as “themes of growing up” as negative controls.

## When the viewer only describes a feeling

Of 1,152 generated evaluation strings, 903 omit all twelve literal genre names. Every string still provides a topic or category. Keep the frozen suite and report [implicit requests](../evals/retrieval/implicit.jsonl) separately. These add 24 training prompts and 48 development prompts. Each scenario pairs a direct preference with a more conversational expression. Keep the pair together when splitting, weighting training examples and estimating uncertainty. One comfort request repeats the authored pilot as a known regression. These examples are hand-authored probes. They cannot establish production prevalence.

**No target genre exists for this slice.** The router, retriever, ranker, teacher and judges receive the request without scenario names, group IDs, variant labels or an inferred target category. Do not require genre selection to dispatch discovery. A prediction can supply a soft hint. Only explicit user constraints justify hard filters. Compare original text against hint-assisted retrieval and preserve an unexpanded candidate path when hints overwhelm the list. Test explicit genre inclusion and exclusion as controls.

The Hybrid replay on the pinned index returned 100 candidates for 23 of 24 direct and 22 of 24 indirect requests. No implicit request created a hard category constraint. Independent review checked 4,500 slots and reproduced five complete lists through the native encoder.

- “Animes that are chill and comfy” retrieved 100 works carrying both Iyashikei and Slice of Life. “Rough day, need something to unwind with” shared four of those 100 and none in the first five. A soft hint can still dominate retrieval.
- “What’ll get my heart racing?” produced 100 racing-tagged works. The direct request for intensity and excitement produced zero with that tag. Check context before treating words as catalog facets.
- Three “feel like” or “feels like” requests triggered reference parsing. One bound “family” to a title and two abstained. Include those failures in end-to-end denominators.

Before fitting or comparing specialists, include both expressions in training supervision and report evaluation routing, underfill, Useful@5 and judgment coverage separately for direct and indirect language. Use the [blind rubric](anime-evaluation.md) against each request independently. Avoid forcing identical results across related requests. Honor stated nuances such as “nothing graphic” even when no deterministic metadata check exists. Empty constraints mean no machine-checkable assertion. Overlap and tag counts alone cannot establish relevance. Block promotion for new misroutes or a decline in implicit Useful@5. Subjective grades remain unavailable.

## Next experiments in order

The [deterministic interpretation experiment](query-rewrite.md) now covers the initial format and routing checks. The numbers above remain the baseline. Subjective grading and serving promotion are pending.

1. **Constraint layer.** Parse format, per-episode versus total runtime, strict inequalities and exclusions from raw text. Keep unknowns explicit. Filter before family collapse and top-100 selection, then recheck eligibility on output. Test “under 20 minutes” at 1,199 and 1,200 seconds, paraphrased durations, ambiguity and no-match behavior. Require zero confirmed violations, report underfill and verify no change on unconstrained requests. Never relax hard constraints silently.
2. **Collect supervision.** Keep discovery evaluation ballots separate. Generate training pools only from the 72 topic-based and 12 implicit training scenarios, applying the title ban before retrieval. Use original request, identical candidates and permitted evidence for each competing method. Grade subjective training examples with a separate, calibrated listwise teacher after target-flip, order, missing-evidence and ID tests. Reject incomplete ballots. Do not expose template intent, category or target labels. Evaluate independently with two blind judges and the agreed rubric. Do not fit on evaluation judgments. No private text to external APIs.
3. **Retrain from release weights.** First compare Hybrid, metadata plus audience, and frozen versus retrained Jina on identical lists. Follow the [native architecture and optimizer recipe](semantic-tuning.md). Freeze all 28 blocks and fit only the two shared projector matrices. For titles use query synopsis, for discovery use the request text. Score candidate synopses by cosine. Normalize binary presence for title targets and agreed teacher gains 0/1/3/7 for discovery. Mask abstentions and absent passages. Use listwise cross-entropy at temperature 0.05 plus 0.1 KL from release scores, skipping lists without support. Keep task means equally weighted. Rebuild five training folds by family or scenario with held families removed from attention. Fit fresh fusion MLPs on out-of-fold features only. Represent unavailable seed audience data explicitly. Compare natural sampling to capped inverse square root category sampling within training folds. Count support before upsampling.
4. **Compare dispatch.** Start with a shared MLP over the eight [fusion features](cf-fusion.md) and explicit reference availability. Compare two same-input specialists trained on title and discovery lists, routed by verified reference presence. Ambiguous references should trigger clarification. For mixed requests collect separate aspect and multi-title training cases before fitting a gate. Test an oracle route as an upper bound. If specialists have complementary errors, try a soft mixture of experts with frozen specialist logits, a two-way softmax gate from query-only features and out-of-fold listwise loss. Check per-expert usage, calibration and latency. Train a learned intent classifier only on split-safe examples if heuristics miss mixed requests. No expert per genre at this support level.
5. **Decision.** Freeze candidate order and evidence, compare three seeds, bootstrap title families and discovery scenarios separately, and report per-category support. Require a positive paired 95% lower bound on the target track, no decline on the other primary metric, no new hard violations and acceptable measured cost before increasing complexity. Report title nDCG and recall separately from discovery Useful@5 and fully judged pooled nDCG. These are development experiments. Reserve fresh groups for final validation before promotion.

## Reproduce locally

Use the private semantic environment with the pinned assets above. Start with a fresh output directory for generation. For an existing study run the supervisor and routing commands directly. The discovery generator alone works without private data.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m training.anime_titles pilot
"$py" -m training.anime_titles hybrid
"$py" -m training.anime_titles contexts
"$py" -m evals.retrieval.swarm_audit_anime
"$py" -m evals.retrieval.anime_routes .tsugimi/research.sqlite .tsugimi/anime-titles-v1
"$py" -m evals.retrieval.discovery_suite --split train > .tsugimi/discovery-train.jsonl
"$py" -m evals.retrieval.discovery_suite --split eval > .tsugimi/discovery-eval.jsonl
"$py" -m evals.retrieval.discovery_suite --implicit --split train > .tsugimi/implicit-train.jsonl
"$py" -m evals.retrieval.discovery_suite --implicit --split eval > .tsugimi/implicit-eval.jsonl
"$py" -m training.discovery_replay .tsugimi/implicit-replay.jsonl --implicit
"$py" -m training.discovery_replay .tsugimi/discovery-pilot.jsonl --pilot
"$py" -m training.discovery_replay .tsugimi/discovery-replay.jsonl
(
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
  .cache/student-env/bin/python -m training.anime_pilot .tsugimi/tuned-pilot.jsonl
)
```

Title splits are pinned in the builder. Discovery exports are pinned in [tests](../tests/test_discovery_suite.py). Recheck native encoding parity, pilot outputs and the independent audit on changes. Rebuild in a new version for any changed query, source, family or label policy.
