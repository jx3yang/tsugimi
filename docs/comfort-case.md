# Why “animes that are chill and comfy” changes so much

2026-12-17 · M2, C5 and C9–C13 · Single development example from the [incremental study](incremental-understanding.md). The earlier studio already interprets mood. The new layer removes a strong signal and changes the text representation. Neither variant is a clean test of adding a hint to the studio.

## What each stage sees

[Studio profile](../training/discovery.py) recognizes chill, comfy, cozy, cosy, relaxing, soothing, laid-back, laid back and peaceful. It substitutes “iyashikei” for those words during facet extraction and checks exclusions. A positive match adds iyashikei and slice of life as preferences. The original request remains intact, followed by “Relaxing, comforting stories with a gentle pace and peaceful everyday moments.” Both MiniLM and Jina see that expansion.

[Proposed interpreter](../training/query_rewrite.py) finds no explicit facets. For retrieval it adds the unit vector of “Gentle, comforting stories with a relaxed pace and low stakes.” to the unit vector of the request and normalizes the sum. Jina sees only the original request. The structured control omits the hint vector too. No language model selects tags or writes any of these sentences.

[Hybrid](../src/tsugimi/recommend.py) uses 0.65 times the fraction of matched terms plus 0.35 times MiniLM cosine plus a rating and entry prior. The two inferred terms each contribute 0.325 if matched. Studio's top five all match both via genres or tags. The proposal gives every work zero term credit. The [index](../src/tsugimi/vectors.py) embeds genres with plot text, falling back to tags or title when the plot is empty. The two lists share only four IDs. Eight studio candidates and 68 proposed candidates lack plot text.

[Tuned fusion](../training/tuned.py) receives term coverage, quality and entry features, missing audience evidence for this virtual seed, and a tuned Jina synopsis score with a missing flag. MiniLM cosine is not a direct input. The same title can get a different Jina score when the ordered list changes. Rank within each list is easier to interpret than cross-list logits.

## Ten results

Retrieval rank counts all 100 candidates. Jina rank counts only the 92 studio or 32 proposed works with nonempty descriptions. The final column is a reading of local catalog evidence, not a label or a claim about what a model reasoned internally.

| Path and final rank | Work | MiniLM cosine | Retrieval rank | Jina rank | Evidence and caveats |
| --- | --- | ---: | ---: | ---: | --- |
| Studio 1 | Mushishi | .415 | 3 | 1 | Quiet encounters with strange natural phenomena. Some stories are unsettling. |
| Studio 2 | Girls’ Last Tour | .426 | 8 | 2 | Companionship and small routines amid ruins. Calm pacing can coexist with bleak subject matter. |
| Studio 3 | You and I Are Polar Opposites | .430 | 4 | 5 | School romance between contrasting personalities. A strong rating helps. |
| Studio 4 | Smoking Behind the Supermarket with You | .387 | 13 | 6 | After-work conversations and relief from a difficult job. Rating helps here too. |
| Studio 5 | Kobato. | .458 | 5 | 4 | Helping others heal gives a warm theme with emotional drama. |
| Proposed 1 | Shanhe Jian Xin Xiao Juchang | .541 | 4 | 1 | Short comedy sketches explicitly described as heartwarming. Thin plot detail. |
| Proposed 2 | Aoi Bungaku Series | .508 | 14 | 2 | A literary anthology. The plot field merely lists six works. The psychological drama and suspense genres give reason for caution. |
| Proposed 3 | Takahashi Rumiko Gekijou | .538 | 16 | 3 | An anthology of everyday troubles and surreal comedy. Stress is central to the description. |
| Proposed 4 | The Dangers in My Heart – Twi-Yaba | .452 | 33 | 4 | School romance side stories. The plot field mostly explains their publication history. |
| Proposed 5 | Guimi Zhi Zhu: Xiaochou Pian | .410 | 31 | 5 | Occult danger and suspense. Weak evidence for low stakes despite a high semantic rank. |

In the proposed pool, Aoi and Twi-Yaba were already third and eighth among candidates with descriptions. Neither received a large promotion relative to that subset. The latter beat the main series during family selection (.452 versus .344 cosine). Its ONA format and title avoided the extra-entry penalty. Selecting a franchise and selecting a starting point deserve separate checks.

## Controlled checks

Use the private [replay](../training/incremental.py) at `39ba66e`, first request. Rebuild both vectors and the unexpanded control with all-MiniLM-L6-v2. Verify the three ordered shortlists, then run the pinned tuned predictor. The independent retrieval reconstruction and the GPU ranking replay each matched all 300 respective positions. Capture the tensor returned by [assemble](../training/cf_jina.py) before standardization. Check that recomputing the averaged network outputs reproduces each order before intervening.

* **Retrieval.** Keeping the studio vector but dropping both terms retains seven studio IDs. Keeping the proposed vector and restoring the terms retains 91 studio IDs. Changing the vector with terms absent still matters. The raw and hinted lists share 52 IDs.
* **Hint.** All five proposed winners were present before the hint. In final order without it they ranked 8, 2, 4, 9 and 34 respectively. Aoi was second either way. With the studio vector and both terms removed it was first.
* **Prompt.** Switching only Jina's query between expanded and original on a fixed studio pool preserves all five positions. On the proposed pool it preserves the first four.
* **Rating.** Replace only the quality input with its within-list mean and rerun the three fusion networks. Studio's third and fourth fall to fifth and sixth. The proposed top five stay in order. All five proposed positions follow the tuned Jina ordering exactly. This does not establish why Jina assigned those scores.
* **Combined candidates.** Alternate the two retrieval lists starting with studio, take the first representative per family and stop at 100. Use the unexpanded request for Jina. Without inferred metadata, Smoking ranks eighth and Twi-Yaba fifteenth. Change only the fusion coverage input to the studio rule and they rank fifth and 46th. Aoi drops from sixth to 57th. This exploratory intervention illustrates the cost of applying full-strength inferred preferences. It establishes no optimal weight.

## Next evaluation

Preserve explicit constraints. Compare independent candidate sources under the same total budget. Distinguish stated preferences from inferred ones in the fusion inputs. Include soothing romance, quiet melancholy, light comedy, explicit aversion to tragedy and literal cold-weather requests. Test whether short or content-free descriptions score highly even under opposing moods. Track entry-point quality and both candidate recall and final relevance on fresh, blinded cases. Keep this example for debugging and out of headline evaluation. No serving changes.
