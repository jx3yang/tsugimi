# Independent metadata and semantic ranking

M2 · C5, C10–C13 · 2026-12-15. Offline development diagnostics only. Preserve serving behavior, the sealed test split and all model weights. The [architecture audit](ranker-architecture.md) explains the native Jina interface and earlier failures.

## Experimental default

Use [scripts/experiment](../scripts/experiment) for single-reference anime ranking. Owner decision on 2026-12-15. The new default is `jina-mlp`. Keep original hybrid as the paired baseline for future comparisons. The default uses the mean of three learned logits, with seeds 17, 29 and 43. It takes the original hybrid's top 100 after reference-franchise exclusion and supported filters, then reorders them by the five-feature MLP using the released Jina synopsis scorer. Use equal weights for unique genre and tag terms, the same local IDF, rating and entry features as training, and checkpoint-specific scaling and missing-value handling. Candidate descriptions can be missing. The input must resolve to one reference with a description. Unsupported requests fail explicitly. Upcoming titles are marked and included. This diagnostic order does not reapply the serving placement cap.

```sh
scripts/experiment "anime like Frieren"
scripts/experiment --compare --k 5 "anime like Attack on Titan" "anime like Cowboy Bebop"
scripts/experiment --compare --json "anime similar to Black Bullet"
scripts/experiment --benchmark
scripts/experiment --benchmark --fresh
```

Run from a provisioned checkout. The launcher selects the offline student runtime documented below. Live inference needs CUDA, the verified Jina model, .tsugimi/research.sqlite, vectors.npz and fusion-jina-v1 with the mlp_plot checkpoints and report. See [vector setup](vectors.md) and the Jina synopsis swap commands below. The benchmark also requires the development fixture, saved fusion scores and community snapshot. The fast version verifies cached synopsis scores by digest. The fresh version reruns Jina. Both regenerate hybrid retrieval, require all seed and candidate IDs in order, reload the MLP weights, check logits against the training export and compute paired metrics. The pinned tokenizer can warn about its regex. Every live input must match the pinned tokenizer JSON and decode losslessly. Private artifacts remain outside Git.

| Development metric | Original hybrid | Experimental Jina MLP |
|---|---:|---:|
| nDCG@10 | .3137 | .4300 |
| Recall@5 | 14.73% | 21.85% |
| Recall@10 | 24.98% | 32.54% |
| Recall@20 | 36.63% | 44.89% |
| Recall@100 | 69.04% | 69.04% |

Across 119 queries, nDCG@10 improved on 85, declined on 32 and tied on two. The paired change was +.1163 (95% interval +.0811 to +.1504). Recall@10 improved on 69, declined on 23 and tied on 27. The change was +7.56 percentage points (+4.47 to +10.63). These development results include changes to both metadata weighting and learned fusion. The isolated head comparisons below explain their individual contributions. Continue to require independent evaluation and license review before serving.

## Contract

1. Freeze retrieval separately. Supply one request, a resolved reference card and 100 distinct eligible candidate families in a fixed order. Keep the candidate IDs in the evaluator. Never use votes or the other head's output to produce a score.
2. The metadata path produces one similarity per candidate. The current baseline uses normalized IDF-weighted genre and tag overlap from [Ranker](../src/tsugimi/recommend.py). Compute IDF on the 101 supplied cards. Genres receive triple weight. Generic features are skipped. Keep rating and entry adjustments separate.
3. The semantic path produces one score per candidate for the same input positions. The [semantic runner](../training/semantic_heads.py) implements two interchangeable evidence choices. With genres, use comma-separated genres with title fallback on both sides. With cards, use canonical request and reference JSON plus each complete F4-no-synopsis-v1 candidate JSON. Fields such as tags and ratings are visible to both full-card scorers. The computation paths are independent but their evidence overlaps. Neither arm measures understanding of a plot.
4. Log model revision, input digest, implementation digest and per-query scores before evaluation. Retain raw floating-point values. The first [card hybrid](../training/jina_hybrid.py) stores metadata and genre MiniLM contributions already weighted by 0.65 and 0.35. The [comparison](../evals/retrieval/heads.py) undoes the semantic factor for the swap. Each comparison uses the same query IDs, positions, weights, evidence tier and labels. Verify missing or nonfinite outputs before aggregation.
5. Combine heads in a separate step. Primary fusion uses 65% metadata rank and 35% semantic rank, averaging ranks within ties. This preserves order under strictly increasing score transforms. It discards confidence gaps. A secondary check uses 0.65 times metadata cosine plus 0.35 times semantic cosine. Different score distributions can change effective weights. An adjusted run adds the same rating bonus and format or entry penalties to each raw blend. Break final ties by ascending snapshot ID. The historical pipeline's upcoming placement rule is outside these raw comparisons.
6. For future experiments lock the other head, fusion, policy and candidate list while changing a single component. Require standalone and incremental metrics, latency, slice and input-order checks before promotion. Tune weights and any learned fusion on training and validation only. Re-evaluate on independent queries with blind labels. The current pools retain the original hybrid order, which is an implicit cue for joint models. Future confirmation requires independent shuffles and first-stage retrieval evaluation.

## Measurement

This rerun uses the 119 single-reference development queries in the [historical study](pretrained.md). The original hybrid chose the 100 candidates using catalog-wide features and description vectors. The shared-card control uses the same resolved references as Jina, restricts IDF to the supplied list and builds new MiniLM vectors without descriptions. No reference franchise is eligible. All methods inherit 69.04% Recall@100. This measures reranking conditional on retrieval.

The March 2022 community snapshot contains incomplete positives. At least three direct recommendations for a title qualify its family. Gain is the largest log2(1 + votes) in the family. nDCG uses the global top-ten ideal and recall uses all supported families. Missing votes get zero gain. Recent titles are disadvantaged. Macro-average across requests. Paired intervals resample requests 10,000 times with a fixed seed. These exploratory intervals omit uncertainty about missing labels and multiple comparisons.

### Embedding ablation

| Scoring rule | nDCG@10 | Recall@10 |
|---|---:|---:|
| Historical description and genre MiniLM alone | .1068 | 8.98% |
| Shared genre MiniLM alone | .1545 | 12.12% |
| Shared genre MiniLM, uniform tie expectation | .1515 | 12.26% |
| Shared genre MiniLM with adjustments | .2076 | 16.64% |
| Shared metadata alone | .2656 | 21.33% |
| Shared hybrid with adjustments | .2987 | 22.97% |
| Historical hybrid with catalog evidence and release rules | .3137 | 24.98% |

Forty queries tie at the cutoff for genre MiniLM. The [ablation](../evals/retrieval/jina_ablation.py) analytically averages the possible placements of tied documents as a sensitivity check. Using retrieval order for ties would carry part of the old ranking into the new method.

## Released model verification

The released v3.5 checkpoint and tokenizer are pinned in [ranker_assets.py](../training/ranker_assets.py). The [single-list runner](../training/jina_release.py) uses the vendor prompt with no optional instruction and its learned projector and FP32 cosine helper. It skips the public wrapper's query cap and retains only the last hidden state. All 100 titles remain in a single context. There is no adapter or weight update. Every input is bound to the manifest and checked against IDs, exact strings, token markers, tokenizer JSON, round-trip decoding and maximum positions. The vendor tokenizer emits a regex warning. The pinned tokenizer and wrapper must agree for every prompt.

The 8 GB GPU uses PyTorch 2.10's windowed FlashAttention operator in BF16. The full layers are causal. Local layers include the current token and up to 1,023 earlier positions. The [sparse replay](../training/jina_control.py) checks the boundary with impulses and compares the original 100-title Attack on Titan example to the public wrapper using that kernel. Both presentation orders matched exactly. The old SDPA run differed from FlashAttention by up to .01253 across all sparse forward scores and changed two winners. Both sides of the input comparison below use FlashAttention.

The compact MiniLM encoder uses a pinned quantized CPU ONNX model. Full cards exceed its 256-token input. Split into consecutive 254-token chunks, add CLS and SEP per chunk, take a mask-aware mean of each chunk, weight by its content length and normalize once. All text is tokenized. The independent chunks lack cross-chunk attention. This is a custom pooling experiment. The short genre-only variant uses the existing single-sequence encoder.

## Examples

The private example report joins original-order results for Attack on Titan, Guilty Crown and Black Bullet. It includes the full prompts, all 100 cards, raw scores, metadata and embedding contributions, original hybrid rank and three complete teacher orders. One isolated GPT-6.3 Astra Codex agent per case received the request and cards in the same order, without scores, labels or method identities. Each was asked to rank all 100 zero-based positions by relevance using supplied evidence and to ignore position. The teacher read cards in chunks. Validate complete permutations and card identity. These are illustrative judgments without independent adjudication or a signed model receipt. The Attack on Titan judge independently demoted upcoming titles. Keep these examples outside training and evaluation labels.

## Head swap on the 119 development requests

Each cell reports nDCG@10 / Recall@10. The metadata-only control is .2656 / 21.33%. Holding its 0.65 coefficient and adding rating and entry adjustments gives .3589 / 27.60%. The latter is the appropriate control for the adjusted rows. Full cards include 3,220 distinct strings split into 9,572 MiniLM chunks. Use the original order for the primary comparison.

| Semantic input and combination | MiniLM | Released Jina |
|---|---:|---:|
| Genres only, standalone | .1545 / 12.12% | .1368 / 11.33% |
| Genres, rank fusion with metadata | .2276 / 18.27% | .2303 / 19.16% |
| Genres, raw blend with metadata | .2382 / 18.35% | .1901 / 15.23% |
| Genres, raw blend with adjustments | .2987 / 22.97% | .2444 / 20.37% |
| Full cards, standalone | .1531 / 13.87% | .1724 / 13.43% |
| Full cards, rank fusion with metadata | .2632 / 21.64% | .2474 / 18.81% |
| Full cards, raw blend with metadata | .2821 / 22.16% | .2722 / 21.59% |
| Full cards, raw blend with adjustments | .3586 / 27.33% | .3419 / 26.97% |

On genres, the paired Jina minus MiniLM rank fusion differences are +.0028 nDCG (95% interval −.0168 to +.0216) and +.89 recall percentage points (−.75 to +2.59). On full cards they are −.0158 nDCG (−.0475 to +.0166) and −2.82 points (−4.97 to −.65). Neither adjusted full-card blend gives a reliable gain over adjusted metadata alone. Jina changes nDCG by −.0170 (−.0345 to +.0003) and MiniLM by −.0003 (−.0139 to +.0129). Keep adjusted metadata as the offline control. Neither method earns promotion from this study. A next independent semantic study should focus on intent slices where tags miss distinctions and explicitly measure overlap with the metadata head. The following synopsis experiment uses an independent input tier.

## Replay with private fixtures

Use the [student environment](matched-pilot.md#replay-with-private-inputs), [pinned inputs](pretrained.md) and the verified matched-v1 packet directory. Use fresh output paths. Run GPU steps sequentially on an 8 GB device. The MiniLM commands require the semantic extras in .venv. These offline diagnostics do not launch a training job.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
py=.cache/student-env/bin/python
d=.tsugimi
"$py" -m training.jina_control "$d/jina-sparse-flash"
"$py" -m training.jina_release "$d/jina-f4-probe"
"$py" -m training.jina_replay "$d/jina-f4-probe"
"$py" -m training.semantic_heads jina "$d/semantic-genres.json"
unset PYTHONPATH
.venv/bin/python -m training.jina_hybrid "$d/jina-f4-details.json"
.venv/bin/python -m training.semantic_heads minilm "$d/semantic-cards.json"
.venv/bin/python -m evals.retrieval.jina_release "$d/jina-f4-probe" "$d/jina-sparse-flash" "$d/jina-f4-details.json"
.venv/bin/python -m evals.retrieval.jina_ablation "$d/jina-f4-details.json"
.venv/bin/python -m evals.retrieval.hybrid_controls
.venv/bin/python -m evals.retrieval.heads "$d/jina-f4-details.json" "$d/semantic-genres.json" "$d/semantic-cards.json" "$d/jina-f4-probe/forward.json"
```

To prepare fresh private examples run `python -m training.jina_examples .tsugimi/jina-examples-v1`. Provide only each folder's request.json and cards.jsonl to the corresponding isolated judge. Save a teacher.json object with a complete order array of 100 zero-based indices and a short reason string. To render existing judgments use the student environment with PYTHONPATH set, then run `"$py" -m training.jina_examples .tsugimi/jina-examples-v1 --render .tsugimi/jina-f4-probe .tsugimi/jina-f4-details.json`. The output index.html contains catalog evidence and is private.

## Why the metadata control works

The [metadata checks](../evals/retrieval/metadata_diagnosis.py) reproduce every baseline overlap score before removing individual factors. Across 3,109 distinct cards after generic-term filtering, 11,750 of 11,760 genre occurrences also appear in the same title's tags. The average card has 3.78 genres and 41.32 tags. A genre boost of three on both sides multiplies a shared coordinate's unnormalized dot product contribution by nine. The final cosine also normalizes both vectors. Keeping each canonical term once avoids that boost.

| Development control | nDCG@10 | Recall@10 |
|---|---:|---:|
| Genres alone | .1290 | 10.85% |
| Genres and tags, triple genre weight without IDF | .2390 | 19.75% |
| Genres and tags, triple genre weight with IDF | .2656 | 21.33% |
| Same with only entry penalties added | .2712 | 21.62% |
| Same with only rating added | .3576 | 27.67% |
| Rating alone | .1628 | 14.58% |
| Tags alone, with IDF | .3203 | 24.99% |
| Union of tags and genres at equal weight, with IDF | .3200 | 24.97% |
| Equal weight with rating and entry adjustments | .3939 | 28.89% |

Equal weighting improves plain nDCG by .0545 (paired interval +.0325 to +.0770). The catalog rating added .0920 (+.0731 to +.1115) under the old weighting. Ratings and votes may both capture audience exposure. Catalog ratings postdate the community snapshot. This does not identify a causal user preference. Removing families known to start after 2022 from each order before scoring still leaves plain metadata at .2909 and released full-card Jina at .1902.

Attack on Titan and Kabaneri share specific tags including isolated society, kaiju and struggle to survive. For Black Bullet the rating and entry adjustments move Attack on Titan from position 24 to 4 with 45 recorded recommendations. They also move Fullmetal Alchemist Brotherhood from 70 to 10 with no recorded support. Inspect both benefits and misses. These are post-hoc diagnostics. Use equal weighting as an exploratory baseline on fresh data before adopting it.

## Full-context input repair

All 238 F4 prompts passed exact tokenizer and card checks. Lengths ran from 37,802 to 69,549 positions, with zero truncation and no extra blocks. Forward nDCG increased by .0697 over sparse (95% interval .0379 to .1016) and recall by 3.36 percentage points (.89 to 5.87). The relative effects of reference resolution and candidate detail are not identifiable in this joint change.

| Same GPU backend | nDCG@10 | Recall@10 | Same winner after reversal |
|---|---:|---:|---:|
| Sparse forward | .1027 | 10.07% | 67/119 |
| Sparse reversed | .1406 | 12.64% | |
| F4 forward | .1724 | 13.43% | 28/119 |
| F4 reversed | .1567 | 13.46% | |
| F4 mean rank across orders | .1458 | 12.78% | |

Forward and reverse F4 top tens shared 5.16 titles on average. This order sensitivity blocks using a single presentation as trusted supervision. The [vendor forward replay](../training/jina_replay.py) on both 59,887-token Attack on Titan orders checked three real marker positions in each of 28 layers against explicit FP32 causal attention. Both passed absolute .01 plus relative .012 tolerance. The largest absolute activation difference was .1192. Recomputed FP32 cosine scores agreed within 3 × 10⁻⁸ with our saved runner scores on this pair. The benchmark runner was subsequently refactored to share input validation and assert short-case parity at startup. Original archives retain their original implementation digest.

## Synopsis-only semantic layer and learned score fusion

The owner's follow-up authorized a separate description experiment. The original F4 snapshot remains unchanged. The semantic path now compares complete reference and candidate descriptions without appending tags, ratings or title fields. Titles and source boilerplate may occur within original prose. All 119 reference descriptions and 11,772 of 11,900 candidate slots were populated. Never fall back to tags in this arm. Keep missing scores explicit. The [MiniLM extractor](../training/plot_features.py) processes 5,795 distinct nonempty texts across fitting and diagnostic pools in 6,181 chunks. An identity, baking paraphrase and unrelated space travel control returned cosines of 1.000, .657 and .074.

### Fit contract

The [CPU trainer](../training/fusion.py) changes only fusion weights. The encoder stays frozen. Hypothesis: a nonlinear function can use plot similarity differently when structured evidence is ambiguous. Check against an identically trained linear function, and repeat both with the plot inputs removed.

- Start from the 6,400 single-reference training intents in the pre-existing training partition. Keep 695 unique seed families with at least one community-supported candidate in their fixed 100. They supply 2,376 qualifying training slots. These are weak positive observations. Unobserved items still compete in the denominator. Selection favors well-covered titles. These results do not measure cold-start generalization.
- The 119 development seed families are disjoint from training seeds. Mask 6,355 training slots from those families in normalization and loss. All cards still contribute to within-pool IDF. Candidate families overlap across splits in 10,581 of the 11,900 development slots. No query ID, title ID, vote, retrieval rank or teacher output is a feature. Validation and sealed test labels remain closed.
- The three scalar inputs are 0.65 times equal-weight metadata cosine, the bounded rating bonus and the entry penalty. The five-input version adds synopsis cosine and its missing indicator. Fill absent similarities with the active training mean. Standardize with training statistics. The metadata variant and ablations were selected after examining development data.
- The linear model learns all three or five coefficients. The MLP learns a dense layer with eight ReLU units and bias, followed by one bias-free scalar readout. It has 40 or 56 parameters. Apply the same function per candidate and optimize listwise cross-entropy over the unmasked slate. The target distribution is proportional to maximum log2(1 + recommendations) per supported family. A softmax over predicted scalar scores supplies the competing distribution. Each query has equal weight. This couples gradients across candidates. The MLP has no cross-candidate attention.
- Fit 40 epochs with AdamW, learning rate .01, weight decay .01 and batches of 64 shuffled queries. Seeds 17, 29 and 43 are separate runs. Report the mean of their logits before sorting, with each run saved separately. No early stopping or seed selection. Verify each checkpoint reload exactly, the direction of the masked gradient and permutation behavior on synthetic examples.

| Fusion study | nDCG@10 | Recall@10 |
|---|---:|---:|
| MiniLM synopsis alone, training-mean imputation | .1178 | 11.42% |
| Equal-weight metadata with adjustments | .3939 | 28.89% |
| Same plus 0.35 times synopsis cosine | .3689 | 28.74% |
| Learned linear, metadata features | .3998 | 29.85% |
| Learned linear, with synopsis | .4002 | 29.35% |
| MLP, metadata features | .4071 | 30.31% |
| MLP, with synopsis | .4121 | 30.75% |

The five-input MLP exceeds the five-input linear model by .0119 nDCG (paired 95% interval .0024 to .0222) and 1.39 recall points (.21 to 2.61). The MLP gains only .0051 nDCG (−.0118 to +.0208) and .44 recall points (−1.17 to +1.97) from adding the plot features. Its three separate runs range from .4062 to .4129 nDCG. Treat this as evidence to test learned fusion on fresh queries. The incremental value of this encoder is uncertain. Do not deploy from this comparison.

For Attack on Titan the five-input MLP ranks Fullmetal Alchemist Brotherhood, Vinland Saga and Demon Slayer first through third. The teacher preferred Kabaneri, which the MLP moved from fifth to fourth. For Black Bullet the synopsis-only MiniLM winner was Ga-Rei Zero. Both MLP variants chose Attack on Titan. Rank changes and user preference require separate validation.

### Reproduction

Use the same private setup as above. The .venv commands need the semantic extras. Set the student PYTHONPATH only for the commands using the student interpreter. Keep derived text, artifacts and all weights private.

```sh
d=.tsugimi
.venv/bin/python -m evals.retrieval.metadata_diagnosis "$d/jina-f4-details.json" "$d/jina-f4-probe/forward.json" "$d/semantic-cards.json"
.venv/bin/python -m training.plot_features "$d/plot-semantic-v1.json"
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
py=.cache/student-env/bin/python
"$py" -m pytest -q tests/test_fusion.py
"$py" -m training.fusion "$d/plot-semantic-v1.json" "$d/fusion-v1"
"$py" -m training.jina_synopsis "$d/jina-plot-v1.json"
unset PYTHONPATH
.venv/bin/python -m evals.retrieval.synopsis_heads "$d/plot-semantic-v1.json" "$d/jina-plot-v1.json" "$d/jina-f4-details.json"
```

## Jina synopsis swap and decision

The subsequent [Jina synopsis pass](../training/jina_synopsis.py) used the same complete descriptions alone for 695 training lists and 119 diagnostic lists. For each request the reference synopsis became the query and all 100 candidate synopses were submitted as passages in one context. No optional instruction. Missing descriptions occupy empty passages and their output scores are discarded. Check all IDs and input hashes before fitting. The standalone [head comparison](../evals/retrieval/synopsis_heads.py) imputes the slate mean for the paired frozen scorers. The following learned comparison uses each head's active training mean and the same missing indicator. Jina's contextual score can depend on other candidates, including masked candidates in the training list. The 6,355 masked positions contribute no target or gradient through their own scores. The frozen Jina path was run once in original order on descriptions. The F4 reversal measurement does not quantify order sensitivity on these inputs.

| Frozen semantic input and learned fusion | nDCG@10 | Recall@10 |
|---|---:|---:|
| Jina synopsis alone | .1985 | 17.15% |
| Adjusted metadata plus 0.35 times Jina synopsis cosine | .3811 | 30.53% |
| Linear metadata and Jina synopsis | .4251 | 32.85% |
| MLP metadata and Jina synopsis | .4300 | 32.54% |

The same three seeds and exact training recipe were used. All four metadata-only controls have identical predictions across semantic swaps. The Jina MLP seed nDCGs range from .4271 to .4325. Relative to the MLP without plots, the Jina MLP adds .0230 nDCG (paired 95% interval +.0077 to +.0382) and 2.23 recall points (+.95 to +3.56). Relative to the MiniLM MLP the gains are .0179 (+.0013 to +.0344) and 1.80 points (+.29 to +3.35). Relative to Jina linear fusion, the MLP difference is +.0049 (−.0061 to +.0159) and −.30 points (−1.63 to +.95). With these data the strongest conclusion concerns the synopsis scorer. A nonlinear combination has no clear advantage over a learned linear combination for this head.

For Attack on Titan the Jina synopsis-only top two were Kabaneri and God Eater, the same as the illustrative teacher. With metadata and learned MLP fusion the first three were Fullmetal Alchemist Brotherhood, The Promised Neverland and Kabaneri. Inspect the interaction between rating and plot relevance before any production change. Keep the simpler linear model as a reference. Evaluate list-order stability, fresh independent judgments and latency before choosing. Jina must rescore a full list per query, while MiniLM catalog vectors can be cached. The research license also limits Jina deployment.

```sh
d=.tsugimi
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
py=.cache/student-env/bin/python
"$py" -m training.jina_synopsis "$d/jina-plot-train-v1.json" --train
"$py" -m training.fusion "$d/jina-plot-v1.json" "$d/fusion-jina-v1" --jina-train "$d/jina-plot-train-v1.json"
unset PYTHONPATH
.venv/bin/python -m evals.retrieval.fusion_compare "$d/fusion-v1" "$d/fusion-jina-v1"
```

## Reference lookup

M2 · C5, C10–C13 · Research CLI only. Resolve one title once before hybrid retrieval. Keep the original query and parsed exclusions. Ordinary aliases retain the existing parser's behavior. For one unresolved name, try punctuation-normalized aliases, verified reference-only names, then whole-word prefixes of indexed aliases. Single-word prefixes require four characters. Multiple prefix matches must share a family and have a matching first TV entry or exactly one released match. Unrelated matches require clarification.

The pinned recommendation catalog excludes works tagged ecchi. For reference inputs only, allow the 563 extra records where this is the only excluded tag, isAdult is unset or false, source IDs are unique, and MAL supplies a synopsis, passes genre checks and assigns G, PG or PG-13. Strip the excluded tag. Keep the candidate postings, document frequencies and archived vectors fixed. Add the reference vector to a temporary view, recompute family exclusions there, and discard that view after retrieval. No extra works enter other queries. This research exception requires separate review for any serving change.

The local helper uses the pinned MiniLM encoder and 128-token genres plus synopsis recipe. Spelling search uses normalized alias prefixes and character sequence similarity. Semantic search uses cosine against the existing plot index plus extra documents encoded on demand in batches of 16. This adds latency to uncertain lookups. On the dressmaking example in the README, the intended series ranked second behind Monster High. Keep these suggestions separate from automatic resolution. Evaluate future automatic rewrites against a labeled set of typos, translated names, plot clues, ambiguous franchises and unavailable titles using top-1 accuracy, recall@5, incorrect automatic selections and abstentions. The frozen ranking replay measures candidate and prediction stability only.

## Free-text discovery

M2 · C5, C10–C13 · Experimental CLI only. Run `scripts/experiment --compare --json "animes that are chill and comfy"` to inspect the shared prompt, soft metadata and explicit filters. This path needs the local MiniLM environment and CUDA. Unknown references in “anime like X” still require resolution.

Discovery uses the user's words as the semantic query for both MiniLM retrieval and Jina scoring. A bounded English rewrite expands calm mood terms with a description of relaxing everyday stories and adds soft Iyashikei and Slice of Life signals. Other free text relies on semantic similarity plus recognized facets. Explicit genre filters and exclusions apply before ranking. Each query has an isolated temporary profile and the same pool of up to 100 candidates for both methods.

On the first live test, metadata cosine favored sparse records such as Doggie Corgi 2 with no synopsis. Discovery now scores the fraction of requested attributes present, independent of unrelated tags. Both methods use this coverage with the existing 0.65 metadata scale. Hybrid retains its 0.35 dense term and priors. The MLP reuses its original weights on this changed feature distribution. The revised top five from Jina-MLP included Mushishi, My Neighbor Totoro and Laid-Back Camp, alongside Frieren and Your Name. Relevance remains mixed. The model was trained on title similarity. Evaluate free text with separate mood, genre and plot judgments, including negatives and ambiguous requests. The 119 title queries only check for regressions.

## Multiple references

M2 · C5, C10–C13 · Experimental CLI only. For “anime like A or B”, hybrid takes each candidate's stronger reference similarity before quality adjustments, family selection and truncation. For “anime like A and B” or comma lists, hybrid averages the normalized reference vectors as usual. An explicit “or” separator anywhere in a mixed list makes the whole list alternatives. Nested logic is unsupported. All reference families are excluded. Unknown names fail before model scoring.

Run Jina once per distinct reference synopsis over the same ordered pool of up to 100. Compute metadata and MLP scores separately for each reference. Combine ensemble logits per candidate using maximum for alternatives and arithmetic mean otherwise. JSON exposes the reference titles and aggregation. Each extra reference adds another Jina pass. These aggregation rules assume comparable score scales across references and have no multi-title relevance benchmark yet.

On “give me animes like attack on titan or death note”, 36 of 100 hybrid candidates scored higher against Attack on Titan and 64 against Death Note. Reversing the references retained the ordered hybrid pool and both live top tens. This checks mechanics and order sensitivity only.
