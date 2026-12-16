# Pretrained rerankers and hybrid scores

M2 · C5 and C10–C13 · 2026-12-15. Replay all 119 single-reference development queries with the same 100 distinct non-seed franchises per query as the [listwise training study](list-mle.md). No fitting, API calls with data or serving changes. The March 2022 [recommendation snapshot](feedback-sources.md) provides incomplete positive labels. Score a family if one title has at least three direct recommendations from the reference. Use the highest log2(1 + votes) gain in each family, global ideal nDCG and all supported families for recall. Average per query. All orders retain 69.04% Recall@100.

## Setup

Use the pinned CUDA environment from scripts/focus setup. Fetch the following immutable checkpoints separately from the offline runs. Each model receives the raw request and JSON cards with title and up to five genres. No reference synopsis or additional candidate evidence. Ties preserve hybrid order. The fixed blend sorts by twice hybrid rank plus model rank.

```sh
.venv/bin/python -m training.ranker_assets jina35 --fetch
.venv/bin/python -m training.ranker_assets qwen4r --fetch
scripts/pretrained-rank jina35 .tsugimi/jina35-v1
scripts/pretrained-rank jina35 .tsugimi/jina35-task 8 --instruct
scripts/pretrained-rank qwen4r .tsugimi/qwen4r-v1 16
.venv/bin/python -m evals.retrieval.pretrained jina35 .tsugimi/jina35-v1
.venv/bin/python -m evals.retrieval.pretrained qwen4r .tsugimi/qwen4r-v1
.venv/bin/python -m evals.retrieval.hybrid_controls
```

Use fresh inference directories. The last three commands replay local scores or components without the GPU. Keep the model cache, inputs, predictions and vote snapshot local. Input and asset digests are checked before comparison. The pinned [Jina implementation](https://huggingface.co/jinaai/jina-reranker-v3.5/blob/e8a93f33f0b22108f8c2364f8484ce3422552fbc/modeling.py) is imported only after verifying its reviewed SHA-256. [Jina v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) uses CC BY-NC 4.0 and this is an offline research experiment. [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) uses Apache-2.0.

## What hybrid knows

The reference resolves to a catalog entity. [Hybrid](../src/tsugimi/recommend.py) uses 0.65 times the normalized overlap of IDF-weighted genres and tags with the reference plus 0.35 times the dot product of [cached MiniLM vectors](../src/tsugimi/channels.py). The vectors include genre and description information for both sides when available. The LLM inputs omit this detail. The ranker also adds up to .11 from the catalog rating and penalizes specials, sequels or later entries. The direct recommendation graph is read by the evaluator only. A catalog rating may reflect some of the same audience preferences as the votes.

We reproduced every frozen hybrid list from the catalog and cached vectors, then reordered only those same 100 candidates. Each control sorts freely, including upcoming titles. Individual channel removals keep the remaining coefficients unchanged. The resulting scores measure ordering within a pool selected by hybrid. They cannot tell us how well a separate retriever would cover the catalog.

| Ordering | nDCG@10 | Recall@10 |
|---|---:|---:|
| Original hybrid | .3137 | 24.98% |
| Hybrid without upcoming placement rules | .3126 | 24.84% |
| Remove rating bonus | .2377 | 20.10% |
| Remove format and entry penalties | .2981 | 24.15% |
| Remove both | .2270 | 19.60% |
| Metadata alone | .2492 | 19.74% |
| Dense similarity alone | .1068 | 8.98% |
| Rating, format and entry adjustments alone | .1567 | 13.68% |
| Metadata plus adjustments | .3303 | 26.43% |
| Dense similarity plus adjustments | .1528 | 12.88% |

Removing both adjustments reduced nDCG by .0868 (paired 95% interval −.1059 to −.0687). The rating bonus accounted for most of the drop in the separate removals. The best observed control, metadata plus adjustments, gained .0165 nDCG (−.0058 to +.0392) and 1.45 recall percentage points (−.40 to +3.39). Both intervals include zero. These exploratory comparisons share development queries. Keep hybrid as the serving default pending a fresh evaluation.

## Jina v3.5

We scored all 100 candidates together per query, in the original order and in reverse, then mapped scores back to candidate IDs. Each default prompt contained 3,630–4,949 tokens. We verified identical token IDs with the released tokenizer JSON and the Transformers wrapper on all 238 default prompts after a tokenizer warning. The optional instruction asks for similar anime by themes, setting, tone, story and audience. It uses the same released projection and cosine calculation. Mean rank combines both presentation orders before truncation.

| Jina order | nDCG@10 | Recall@10 | Blended nDCG@10 | Blended Recall@10 |
|---|---:|---:|---:|---:|
| Original | .1041 | 9.97% | .2728 | 21.63% |
| Reverse | .1370 | 12.37% | .3019 | 24.02% |
| Mean rank | .1155 | 10.65% | .2980 | 23.40% |
| Instructed original | .1171 | 10.68% | .2956 | 22.52% |
| Instructed reverse | .1470 | 12.61% | .3139 | 24.23% |
| Instructed mean rank | .1282 | 11.55% | .3099 | 23.90% |

Reversing the input preserved 65 of 119 winners and an average of 6.24 titles in the top ten. With instructions these became 70 and 6.34. The strongest observed blend changed nDCG by +.00013 (−.0326 to +.0317) and recall by −.75 percentage points (−2.81 to +1.24). Neither provides evidence of an improvement.

The default original order displaced 264 supported top-ten entries and added 97. Of 1,190 result slots, 118 were from franchises whose earliest known year was after 2022, versus 151 for hybrid. Removing those franchises after scoring and refilling from the same pool raised Jina to .1151 nDCG and 11.09% recall, versus .3442 and 27.93% for hybrid. Unknown years remain eligible. This sensitivity check cannot recover missing votes for older titles.

The [case studies](ranker-cases.md) include four specific recommendation lists, independent full-catalog retrieval controls, vote threshold sensitivity and a follow-up on reference title and genres.
