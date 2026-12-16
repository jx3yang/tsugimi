# Human feedback sources for anime relevance

M2 · C5, C9–C13 · Source audit on 2026-12-14. With no human labelers available, use aggregate recommendations as a [development proxy](golden-dataset.md#operational-evaluation-without-human-labels) for single-title queries. Keep the source snapshot separate from model judgments. User satisfaction and release relevance remain unverified.

## Aggregate item recommendations

The strongest fit is [svanoo’s MyAnimeList dataset v2](https://www.kaggle.com/datasets/svanoo/myanimelist-dataset/versions/2). Its [publisher metadata](https://www.kaggle.com/api/v1/datasets/view/svanoo/myanimelist-dataset) describes 13,379 anime and separate recommendation and relation flags. The Kaggle listing labels the dataset CC0 and dates this version to March 2022. A [single-file download](https://www.kaggle.com/api/v1/datasets/download/svanoo/myanimelist-dataset/anime_anime.csv?datasetVersionNumber=2) succeeded without credentials. It returned a ZIP containing only anime_anime.csv, a 9,932,213-byte tab-delimited table with SHA-256 `3c8aa6e52620aa291d99fa8918ba009ccbe713c34ef580a2e0cca0f0c59c5b5a`. No user profiles, histories, reviews or friendship files were required for this audit.

- Of 214,271 rows, 127,731 are relation-only and 927 have both flags. Filtering to recommendation=1 and related=0 leaves 85,613 unique ordered pairs across 6,372 source titles. A relation such as a sequel is a poor independent signal for similar-to requests.
- Join animeA and animeB to the [research catalog](mal-bulk.md) by MAL anime ID. Both endpoints matched on 45,873 rows, spanning 3,996 source titles. At num_recommenders ≥ 5, this falls to 3,795 rows and 905 source titles. Report coverage alongside recall.
- Attack on Titan (MAL 16498) has 177 outgoing recommendation-only rows, 124 with a local target. The largest counts include Kabaneri (28623, 101), Seraph of the End (26243, 51), The Promised Neverland (37779, 48) and Black Bullet (20787, 45). These are archived counts, with no verification of unique voters. The Kabaneri reverse edge also has 101. Never sum the two directions.
- The 85,613 rows collapse to 42,833 unordered pairs. Split both directions together and group franchise variants before fitting. Most counts equal two. Run threshold sensitivity checks and compare against popularity. Missing edges are unknown. Newer releases are systematically missing. Exclude this graph from the retrieval inputs of any test that treats its edges as targets. Keep its proxy metrics separate from human nDCG.

## Other sources screened

| Source and listing label | Evidence and suitability |
|---|---|
| [Hernan4444, MyAnimeList Database 2020](https://github.com/Hernan4444/MyAnimeList-Database) · [Kaggle CC0](https://www.kaggle.com/api/v1/datasets/view/hernan4444/anime-recommendation-database-2020) | The publisher reports 109 million list rows, 325,772 users and 17,562 anime. Completed, dropped and plan-to-watch statuses differ. Zero means unrated. A privacy-reviewed aggregate of shared completions or high scores could measure audience overlap. Popularity and shared exposure confound similarity. |
| [Patel, Anime Reviews & Sentiment v2](https://www.kaggle.com/api/v1/datasets/view/patelris/anime-reviews-and-sentiment-dataset-2026) · CC BY 4.0 | The publisher reports 1,490 reviews with sentiment tags, scores, reactions and preliminary/spoiler flags. A title-level aggregate could help investigate review tone. A positive review does not establish that a particular request is satisfied. Avoid importing usernames and review text. |
| [ayan4m1, MAL recommendations](https://huggingface.co/datasets/ayan4m1/myanimelist-recommendations) · MIT | The viewer reports about 88.9k rows and the card describes roughly 4,000 popular titles. The prompts are templated and candidate titles occur in generated message wrappers alongside community explanations. Prefer stable MAL IDs and separate counts over text extraction. |
| [Stoicstatic, MAL Top 10k v5](https://www.kaggle.com/api/v1/datasets/view/stoicstatic/mal-top-10k-anime-details) · CC0 | The publisher reports about 45k recommendations and 85k reviews from October 2020. This overlaps the same upstream community and cannot serve as an independent second panel. |

The alternative sources above were checked through publisher metadata and dataset cards only. The license labels describe uploader declarations. Underlying MAL terms and rights to republish or train on contributor content remain unverified. Keep the isolated table local, preserve source attribution and verify permitted use before redistribution, training or deployment. No live MAL scraping was performed.

## Local pilot

The [Cooper Union v1 dataset](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database) publishes randomized user IDs, MAL IDs and 1–10 ratings. The [listing](https://www.kaggle.com/api/v1/datasets/view/CooperUnion/anime-recommendations-database) specifies -1 for watched without a rating and labels the upload CC0. The ratings file actually contains 7,813,737 rows, 73,515 distinct pseudonyms, 11,200 IDs, 1,476,496 unrated views and seven repeated user-item rows. The listing describes a larger universe. Of the observed IDs 7,571 map to the filtered research index. No usernames, review text or profiles were downloaded. Keep the pseudonymous archive private.

Reproduce from the project root after creating the [research index and vectors](vectors.md), the [synthetic queries](benchmark-generation.md) and the [teacher input](teacher.md). Keep all evidence private. The following downloads target individual files only. Reuse existing verified files if present.

```sh
umask 077
mkdir -p .cache/ratings
cd .cache/ratings
curl -fLsS 'https://www.kaggle.com/api/v1/datasets/download/CooperUnion/anime-recommendations-database/rating.csv?datasetVersionNumber=1' -o ratings.zip
curl -fLsS 'https://www.kaggle.com/api/v1/datasets/download/svanoo/myanimelist-dataset/anime_anime.csv?datasetVersionNumber=2' -o pairs.zip
unzip -p pairs.zip anime_anime.csv >anime_anime.csv
cd ../..
py=.venv/bin/python
db=.tsugimi/research.sqlite
pairs=.cache/ratings/anime_anime.csv
"$py" -m evals.retrieval.ratings_snapshot .cache/ratings/ratings.zip --mal-id 16498 > .tsugimi/aot-overlap.json
"$py" -m evals.retrieval.feedback "$db" "$pairs" .tsugimi/benchmark.jsonl --weak .tsugimi/community.jsonl > .tsugimi/community-report.json
"$py" -m evals.retrieval.triage "$db" "$pairs" .tsugimi/aot-overlap.json .tsugimi/teacher-v1.jsonl > .tsugimi/triage.jsonl
```

Use a fresh --weak output name on replay. The pinned ratings reader discards all copies of repeated pairs. It uses [user-centered cosine](collaborative.md) for a single seed, skips profiles outside 3–200 explicit scores, requires 50 informative co-raters, and shrinks by n/(n+100). The degree cap excluded 8,638 profiles. The data lacks timestamps for a temporal split. This is historical audience analysis only.

For Attack on Titan, 2,377 neighbors passed the support cutoff. Kabaneri has 101 direct recommendations but a signed rating similarity of −0.083 across 1,473 informative co-raters. Nichijou has no observed direct suggestion in the filtered graph yet scores +0.187 across 1,421 co-raters. Similar viewing preferences and similar stories answer different questions. A negative value does not establish a negative recommendation.

## Observed-vote evaluation

Use only single-reference cases. Require three recommendations per edge and at least five distinct other families per seed. The run produced 1,418 weak observations across 119 of 2,500 eligible queries (4.76%). For each family take its highest log2(1 + votes) gain and count it once. Truncate at ten, discount by log2(rank + 1), and normalize against the ideal observed ordering. Unknown pairs have no observed gain. Never export them as explicit dislikes. The controls below do not use the evaluation graph at inference. See the [Jina-MLP comparison](ranking-heads.md#experimental-default) for learned fusion fitted on separate references. BM25 is the unfiltered diagnostic.

| Method | Observed-vote nDCG@10 |
|---|---:|
| BM25 | 0.0042 |
| Metadata | 0.3115 |
| MiniLM | 0.1085 |
| Hybrid | 0.3137 |

The hybrid-minus-metadata effect was +0.0023 with a 95% paired bootstrap interval of [−0.0184, +0.0234] resampling the 119 seed families 10,000 times, seed 42. This estimate applies to a popular, older subset. It provides no clear reason to promote hybrid. The score measures recovery of recorded recommendations. It does not estimate human satisfaction or cover genre and multi-reference intent.

## Using the proxy now

Rank without the evaluation edges, freeze candidate IDs and scores, then join the pinned recommendation-only edges. [Co-like expansion](expansion.md) uses a separate ratings archive. Shared popularity and audience effects still limit the comparison. Treat missing evidence as unknown. Report supported seed and candidate counts and verify both directions of a pair stay together in any new split.

## Building a human benchmark

Deferred until independent labelers are available.

Freeze the weak observations separately. For each real request pool diverse top results, direct suggestions and plausible hard negatives. Run an independent model blinded to method and counts. Store prompt, model, inputs, uncertainty and disagreement. Join the signals for sampling, then hide them again from reviewers. Sample agreement cases as well as conflicts to avoid bias. Require two independent human grades and adjudication for the human test split. Split seed families and mirrored edges together before using any weak labels for training. If a ranker later consumes the recommendation graph, evaluate it on disjoint evidence.

The [local model](teacher.md) failed the seven-pair discrimination check. Three voted candidates got zero and two triggered abstentions. Keep these votes for error analysis only. Triage leaves every human grade null. Do not teach or evaluate a ranker against a model that has failed its controls.

## Ratings refresh audit · 2026-12-16

**Selected for private diagnostics.** [MRamazan, User Animelist Dataset](https://huggingface.co/datasets/mramazan/User-Animelist-Dataset/tree/6d0f78003440a90ca9a417389f13c47387f0c942), revision dated 2025-07-28. The [publisher](https://github.com/MRamazan/User-Animelist-Dataset) describes multi-site ratings and no event timestamps. The Hugging Face card declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes here include deduplication, linking by MAL URL, score thresholding, family aggregation and local statistical evaluation. Keep raw files and predictions private. Underlying platform rights, identity overlap and equivalence of scoring scales across sites remain unresolved. No deployment or redistribution approval is implied.

The archive uses its own anime namespace. The 20,237 metadata rows have unique IDs and MAL URLs. Exactly 13,691 MAL links resolve to our catalog. Treating source IDs as MAL IDs would give 13,690 incorrect keys among these matches. For example, source 1 is Howl’s Moving Castle, MAL 431. MAL 1 is Cowboy Bebop. The file revision and title year do not date viewer activity. The NumPy ratings are integers including zeros despite the card’s minimum 0.1. Avoid interpreting zeros as dislikes. No verified recurring anonymized ratings feed emerged.

| Alternative | Evidence from schema or publisher | Decision |
| --- | --- | --- |
| [June 2026 MAL/Jikan](https://www.kaggle.com/datasets/nafiulislam490/comprehensive-myanimelist-mal-dataset-2026) | CSV header includes username, score, episodes and updated_at | A list edit can change updated_at. Skip identifiable records. |
| [MAL user archive](https://www.kaggle.com/datasets/dousitekounarundarou/largest-myanimelist-user-dataset-youll-ever-find) | Anime Parquet schema includes username, update and watch dates | Skip identifiable records. No rating history verified. |
| [Neelagiri](https://www.kaggle.com/datasets/neelagiriaditya/anime-dataset-jan-1917-to-oct-2025) | Username, status and score without event time | Skip. |
| [Bsurya27](https://www.kaggle.com/datasets/bsurya27/myanimelists-anime-and-user-anime-interactions) | Numeric user ID, score and status without event time | Pseudonymization unverified. Skip. |

### Reproduce or check for updates

Run in the repository after preparing the [research index](mal-bulk.md), [Cooper cache](colikes.md), [vectors](vectors.md) and [119 frozen lists](ranking-heads.md#experimental-default). Use the project’s Python 3.14 semantic environment. The first command requests only revision metadata. The second fetches the pinned files, about 1.79 GB. It resumes incomplete transfers, verifies both SHA-256 digests and refuses to overwrite an existing mismatched snapshot.

```sh
.venv/bin/python -m evals.retrieval.ratings_source
.venv/bin/python -m evals.retrieval.ratings_source --fetch
uv pip install --target .cache/cf-libs --python .venv/bin/python --no-deps scipy==1.18.1
export PYTHONPATH=.cache/cf-libs
.venv/bin/python -m pytest -q tests/test_ratings_graph.py tests/test_profile_replay.py
.venv/bin/python -m evals.retrieval.graph_replay .tsugimi/graph-replay-v1.json
.venv/bin/python -m evals.retrieval.profile_replay
```

Use a new private filename on each replay. The first replay emits two JSON lines of aggregate data and writes only ordered candidate IDs locally. The second emits aggregate metrics. See [anonymous item retrieval](retrieval-methods.md) and [three-like profile reconstruction](profile-replay.md).

A weekly metadata check is proposed. No scheduler is enabled. When `review_needed` is true, retain the old revision, inspect the new card, redistribution terms, schema, duplicate policy, score histogram and ID namespaces. Pin new sizes, hashes and revision in a separate checkout and cache. Compare support per release cohort and run both replays before considering a switch. Never concatenate revisions with overlapping accounts. If the publisher stops updating, report stale coverage and keep content retrieval available. Without event timestamps there is no defensible recency decay or chronological holdout.

### Observed full-file audit

Both published digests matched. The first run stopped on out-of-order profiles. In the full file 14,650 viewer IDs occur in disjoint runs. The corrected loader merges overlapping ID ranges and sorts only disordered windows before splitting work into whole-viewer chunks. The supervisor independently regrouped the disjoint IDs and verified the cleaning counts.

| Stage | Observed |
| --- | ---: |
| Rows / distinct source viewer IDs | 148,170,496 / 1,774,522 |
| Zero scores / rows in repeated pairs, including all copies | 186,337 / 6,151,399 |
| Unique positive-score rows after both exclusions | 141,845,485 |
| Viewers with more than 200 such scores, excluded | 192,737 |
| Mapped likes ≥8 before title support filtering | 33,958,992 |
| Likes / viewers after ten-like title threshold | 33,946,397 / 1,525,424 |
| Supported works in current catalog | 7,197 of 18,313 |

The zero and repeated-pair counts overlap. Support means at least ten retained high scores. It says nothing about the number of useful neighbors. The original Cooper index supported 2,916 works under the same recipe. The new graph includes 350, 286 and 93 works with local release years 2023, 2024 and 2025. Another 29 have catalog years 2026 or 2027, later than the archive revision. Release schedules change and advance ratings are possible. For example, Dorohedoro Season 2 has year 2025 in the source mapping and 2026 locally. Never interpret this as observed viewing through 2027. Future and undated interactions cannot be distinguished here. This limits chronological evaluation and current-season claims.
