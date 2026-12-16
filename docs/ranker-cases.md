# Why hybrid wins some anime searches and loses others

M2 · C5 and C10–C13 · 2026-12-15. These are deliberately selected development cases, including some of the largest differences. The [pretrained comparison](pretrained.md) covers the full sample. No serving changes.

## The same 100 choices

Each cell gives nDCG@10 and the number of supported franchises in the top ten. Divide that count by the row denominator for Recall@10. Jina v3.5 saw the hybrid list in its original order. Task adds the anime instruction. Qwen here means the [fine-tuned 0.8B pointwise model](focus.md#full-pool-results--2026-12-15).

| Reference | Supported overall | Hybrid | Jina | Task | Qwen |
|---|---:|---:|---:|---:|---:|
| Attack on Titan | 37 | .823 · 8 | .114 · 2 | .099 · 2 | .412 · 4 |
| Majo no Takkyuubin | 6 | .816 · 5 | .089 · 1 | .085 · 1 | .112 · 1 |
| School Rumble | 22 | .107 · 1 | .413 · 4 | .316 · 4 | .066 · 1 |
| Ano Natsu de Matteru | 8 | .147 · 2 | .425 · 2 | .292 · 2 | .282 · 3 |

**Attack on Titan.** Koutetsujou no Kabaneri had 101 direct recommendations. It ranked second in both the independent metadata and MiniLM searches, first in hybrid, 19th in Jina and 18th with the instruction. Jina also moved Owari no Seraph (51 votes) from fourth to 91st. Its new winner Jujutsu Kaisen came from rank 97 and had two votes, one below the cutoff. At a two-vote threshold hybrid would still have nine hits against three. This illustrates both the value of agreement across channels and the limits of treating a plausible recommendation as a measured hit.

**Majo no Takkyuubin.** All five of Jina's first choices contain the word *Majo*. Their vote counts were 2, 0, 0, 0 and 0. The same five occupied the first five positions after reversing the input. Flying Witch (11 votes) ranked first in MiniLM and hybrid but fell to 19th in Jina. Howl no Ugoku Shiro (five votes) fell from tenth to 87th. The repeated word is a clue worth testing with alternate reference names. It cannot establish which feature the model used.

**School Rumble.** Hybrid's first result Seihantai na Kimi to Boku is dated 2026, beyond the March 2022 snapshot. Jina lifted Azumanga Daiou The Animation (eight votes) from 33rd to first and Gamers! (three votes) from 80th to second. Gekkan Shoujo Nozaki-kun and Sakigake!! Cromartie Koukou also entered its top ten. The improvement survived the anime instruction. This case shows why preserving the original top ten can miss genuine opportunities.

**Ano Natsu de Matteru.** Both methods recovered two of eight supported families. Hybrid placed Toradora! (17 votes) seventh and Kiznaiver (three) eighth. Jina promoted Ano Hi Mita Hana no Namae wo Bokutachi wa Mada Shiranai. (32 votes) from 50th to first and Tsuritama (six) from 88th to tenth. Recall stayed at 25% while the strength and placement of the matches raised nDCG.

## Checks across all 119 requests

- **Evidence differs.** Hybrid resolves the reference and uses both sides' weighted genres and tags, cached genre and description embeddings, and a rating and entry-point adjustment. The rerankers saw the request and short candidate cards. No direct recommendation counts enter [hybrid scoring](../src/tsugimi/recommend.py). Ratings can correlate with community labels. The catalog includes later releases, so this is not a historical simulation.
- **Full-catalog ablation.** All frozen hybrid lists replayed exactly. Re-running retrieval with the prior set to zero reduced nDCG from .3137 to .2407 and recall from 24.98% to 20.35%. Metadata plus the prior alone reached .3115 and 24.50%. MiniLM plus the prior reached .1085 and 8.32%. These [retrieval variants](../src/tsugimi/channels.py) can change the pool and family representative. They answer a different question from rescoring the fixed 100. They suggest the structured match and prior account for much of hybrid's advantage here.
- **Title overlap.** Extract the alias after “like” or “similar to” and count shared lowercase ASCII alphanumeric tokens of at least four characters with the winning title. Jina matched on 19 queries, with just one supported winner in those 19. Hybrid matched on two, with one supported. The instructed and reversed Jina runs matched on 17 and 22 respectively. This exploratory test also catches generic words and potential franchise grouping errors.
- **Cutoff sensitivity.** Across 1,190 top-ten slots, hybrid recovered 502, 298 and 210 entries at thresholds of two, three and five votes respectively. Jina recovered 291, 131 and 84. These are counts on the original 119 queries with no reselection. They are distinct from macro recall.

The labels are the maximum recorded suggestion count for a title within the franchise. Zero means no qualifying edge was found in the mapped snapshot. Missing labels cannot establish human disinterest. Only 119 of 2,500 single-reference requests had at least five supported families. These queries have been reused for development. Before a release decision, blind-grade fresh examples with the same evidence available to both systems, including newer titles, and repeat the reference-alias test.

## Reproduce

Use the private inputs in the [pretrained comparison](pretrained.md), prior pointwise scores and locked semantic environment. This command performs no model downloads or GPU inference.

```sh
.venv/bin/python -m evals.retrieval.ranker_cases > .tsugimi/ranker-cases.json
```

The report includes per-title ranks, family votes and full-catalog variants. A missing rank means the candidate ID was absent from that variant's top 100. The optional 4B column appears when the corresponding frozen scores exist.

## Reference information control

To follow up on the title matches, replayed Jina on identical cards in hybrid order. The named variant appends the reference's full genre list to the actual request. The anonymous variant substitutes a generic similarity request with those same genres. The anonymous variant also changes phrasing, so it cannot isolate the title alone.

| Query shown to Jina | nDCG@10 | Recall@10 | Winning titles sharing an original reference word |
|---|---:|---:|---:|
| Original | .1041 | 9.97% | 19 |
| Original plus genres | .1586 | 13.95% | 15 |
| Anonymous plus genres | .1667 | 13.83% | 2 |

Adding reference genres improved nDCG by .0544 (paired 95% interval .0253 to .0854) and recall by 3.98 percentage points (1.63 to 6.36). Hiding the title and standardizing the wording changed nDCG by +.0081 (−.0036 to +.0203) and recall by −.12 points (−1.31 to +1.20). The latter changes are inconclusive. Missing reference context contributes to the gap. Title overlap alone does not explain it.

For Majo no Takkyuubin the named variant ranked Majo Minarai wo Sagashite first. The anonymous variant ranked Kaze no Tani no Nausicaä first and recovered two supported results instead of one. For Attack on Titan, both variants still chose Jujutsu Kaisen first and recovered one supported result. Treat this control as exploratory because the cases motivated the test.

Run once before the case report using the same environment and model cache.

```sh
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTHONPATH="$PWD/.cache/q35-env/lib/python3.12/site-packages" \
  .cache/student-env/bin/python -m training.reference_probe .tsugimi/jina35-v1/reference.json
```
