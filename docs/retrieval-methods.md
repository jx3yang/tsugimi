# Collaborative retrieval for anonymous requests

M2 · C5, C10–C13 · Investigation, 2026-12-16. The [current audience index](colikes.md) measures shared likes. The [expansion study](expansion.md) tested replacing Hybrid’s tail. The alternatives below are proposed experiments. Keep the research default unchanged.

## What the paths actually compute

Let X be a binary users-by-works matrix of unique eligible likes. Let Dᵤ and Dᵢ be diagonal user and work degree matrices. Use zero for the inverse degree of isolated nodes. A row vector q selects the reference work. A request like “anime like Frieren” has no known user profile.

| Path | Scores before final eligibility checks | What changes |
| --- | --- | --- |
| I → U → I | qG, with G = XᵀX | Counts shared fans. Our incumbent additionally normalizes by audience sizes, shrinks small overlaps and suppresses low support. |
| I → U → I, random walk | qP, with P = Dᵢ⁻¹XᵀDᵤ⁻¹X | Split mass equally among fans and then among each fan’s likes. A fan of 100 works gives each one less weight than a fan of five. |
| I → U → U → I | qXᵀSX, with user affinity S | When S = XXᵀ this equals qG² by associativity. When S = Dᵤ⁻¹XDᵢ⁻¹Xᵀ and the outer steps also divide by source degree, this equals qP². |
| U → U → I | One row of SX | Personalization for a known viewer. An anonymous visitor can supply several likes as a temporary profile and vote through the nearest historical viewers. With one seed and unweighted overlap all fans tie. |

**The third path can find a work with no direct fans in common.** Suppose one person likes A and B, another likes B and C. Starting from A, qP is (½, ½, 0) and qP² is (⅜, ½, ⅛). The bridge through B reaches C. Use this synthetic example to verify orientation, degree normalization and mass conservation before filtering. Real outputs must respect aggregate privacy thresholds.

These identities include self loops and intermediate returns to the seed. Removing diagonals, thresholding, shrinking edges or retaining only top neighbors can change them. Squaring the released [co-like cache](colikes.md) cannot reconstruct the exact user walk. Use sparse multiplies from authorized raw rows or retain sufficient private aggregates during ingestion. Never build a dense users-by-users matrix.

## Recommended order

1. **Rebuild the same baseline on each source.** Audit duplicates, score scale, source-specific ID namespaces, work mapping, support and age by release cohort. Keep old and new sources separate. Compare the same scoring recipe on common works, then measure incremental coverage on the full catalog. An archive upload date cannot date an interaction.
2. **Test diffusion.** Compare qP, qP² and an equal mixture. Add a separate candidate popularity penalty dividing by the square root of candidate degree on supported items. This tests the idea behind [RP³β](https://doi.org/10.1145/2792838.2800180) on item-start walks. The original uses a three-step walk from a user. Use sparse row batches for the evaluation seeds. Measure extra reach and concentration on popular franchises. If useful, test polynomial filters from [Turbo-CF](https://arxiv.org/abs/2404.14243).
3. **Test conditional item similarity.** [EASE](https://arxiv.org/abs/1905.03375) learns directed item coefficients by minimizing squared reconstruction error plus ridge regularization with a zero diagonal. For H = (G + λI)⁻¹, Bᵢⱼ = −Hᵢⱼ/Hⱼⱼ off the diagonal. Score qB. A coefficient can be negative. Test whether conditioning on other titles reduces generic popularity matches. Use the unsuppressed Gram matrix privately and estimate memory before fitting. At 18,313 items one dense float64 matrix alone occupies about 2.5 GiB. Factor once and solve for the needed rows using symmetry, or restrict to a fixed supported vocabulary for every comparator.
4. **Test genuinely different user neighborhoods.** For each seed fan, exclude self, select the 50 highest cosine-similarity viewers with positive overlap and normalize their votes. Compare against unrestricted similarity with the same normalization. Repeat with the seed family masked when finding neighbors to test whether other tastes carry useful information. Bound runtime with a fixed deterministic sample of fans shared by both arms and report approximation error on small cohorts. Keep this offline. A user-neighbor graph requires handling individual histories.
5. **Escalate only on evidence.** [GF-CF](https://arxiv.org/abs/2108.07567) adds a low-rank graph component. [LightGCN](https://arxiv.org/abs/2002.02126) learns graph embeddings. The latter targets user–item prediction. A separate item cosine or aggregate fan score needs its own validation for anonymous retrieval. Sequential models require trustworthy ordered events. Defer prospective personalization until users supply histories with permission.

## Evaluation without human labelers

- Freeze one source, X, support policy, mapping, family graph, query set and compute budget per method comparison. Use identical eligibility and deterministic ties. Remove all reference families and duplicates before taking the top K. For absent seeds abstain in standalone evaluation and fall back to Hybrid for combined evaluation. Report abstentions and underfilled lists. Never infer dislike from missing data.
- Start with popularity, current co-likes and Hybrid controls. Primary retrieval endpoint is family Recall@100 on all [119 development cases](ranking-heads.md#experimental-default). Also report supported-only results, marginal relevant families beyond Hybrid, nDCG@10, Recall@10, diversity, build cost, memory and query latency. Treat historical recommendation counts as a proxy with exposure bias. Do not select the best of many variants and report its development interval as confirmation.
- For an end-to-end comparison, retain Hybrid’s first 100 and append up to 20 unique external families. Compare with Hybrid extended to the same actual size and with the original 100. Check token limits and frozen model behavior at the longer length before rescoring whole lists. Report Recall at the actual pool budget separately from final top-ten metrics. The current fixed-100 replay requires a new contract for this test.
- For a second diagnostic, split whole viewers before computing any counts. In held-out profiles, use a seed to predict other liked families. With reliable event times, train before a global cutoff and measure subsequent new likes. Without them, report static co-preference reconstruction only. Keep separate from explicit recommendation recovery. Apply [paired evaluation and independent verification](golden-dataset.md#operational-evaluation-without-human-labels).

## Registered development run · 2026-12-16

Before reading outcomes, freeze the existing 119 seed families and original 100 candidate IDs, 2022 suggestion proxy and catalog. First compare the existing Cooper shrunk cosine with the identical recipe on [M. Ramazan’s July 2025 revision](https://huggingface.co/datasets/mramazan/User-Animelist-Dataset/tree/6d0f78003440a90ca9a417389f13c47387f0c942). Then use that one new graph for all other arms. No checkpoints, reranking, paid calls or model selection. Only private offline diagnostics. Fail closed on digest, ID, graph normalization or eligibility mismatch.

- Drop every copy of repeated user–title pairs. Treat zero as unknown. Count unique positive scores across all titles before mapping or thresholding. Exclude viewers with more than 200. Keep scores of at least 8 linked by MAL URL to the catalog. Retain items with at least ten eligible fans. Compare popularity, raw shared fans, cosine, shrunk cosine, Jaccard, normalized P, P², their equal blend and P divided by square root of destination degree. Require ten shared fans for direct methods. For diffusion, report both a direct-support-matched arm and an unrestricted endpoint arm with item support intact. This separates the scoring change from access to indirect neighbors.
- Standalone primary metric is macro family Recall@100. Empty lists count as zero. Secondary metrics include nDCG@10, Recall@10 and distinct families. Separately measure marginal Recall from up to 20 new families after preserving Hybrid’s 100, with actual budgets reported. This is a coverage diagnostic. Hybrid alone at 100 has less budget than a union. Exclude seed families and non-released candidates except ongoing works for CF. Order ties by smaller local ID. Save predictions before scoring. Compare with paired 95% bootstrap intervals against the same-source shrunk cosine. Describe all comparisons as exploratory.

## Development results

Run the [source audit and replay commands](feedback-sources.md#reproduce-or-check-for-updates). The registered plan is in commit `24a3b20`. No Jina or MLP ran in this test. nDCG and Recall@10 below describe the order produced by each retriever alone. The last column uses Hybrid’s 100 plus 20 additional families from that row. Compare this with Hybrid alone extended to 120. Cooper added 20 on only 95 queries and zero on 24, averaging 115.97 candidates. Its matched Hybrid control was 72.44%.

| Retriever | nDCG@10 | Recall@10 | Recall@100 | Distinct families at 100 | Union recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid | .3137 | 24.98% | 69.04% | 2,762 | 72.82% |
| Cooper shrunk cosine | .3106 | 22.97% | 52.27% | 594 | 78.35% |
| New popularity | .0721 | 4.86% | 27.07% | 101 | 71.21% |
| Shared fans | .2131 | 15.11% | 56.99% | 492 | 75.78% |
| Cosine | .4303 | 33.50% | 74.86% | 1,238 | 81.21% |
| Shrunk cosine | .4312 | 33.56% | 73.90% | 1,035 | 81.45% |
| Jaccard | .3662 | 28.13% | 68.72% | 1,187 | 79.78% |
| Walk P | .2289 | 16.21% | 59.42% | 538 | 75.88% |
| P divided by √destination degree | .4383 | 33.64% | 74.88% | 1,264 | 81.44% |
| P² with direct support mask | .0882 | 6.25% | 36.69% | 191 | 72.82% |
| P² | .0882 | 6.25% | 36.69% | 187 | 72.82% |
| Equal blend of unmasked P and P² | .1485 | 10.84% | 51.66% | 379 | 73.73% |

### What changed

- **Source.** Matching the shrunk cosine formula, the new graph answered all 119 requests. The paired Recall@100 gain was 21.63 percentage points (95% interval 16.53–27.18). In a post-hoc check on the 95 covered by both, recall went from 65.47% to 73.84% (54 wins, 8 losses, 33 ties). The 24 previously empty cases averaged 74.11% on the new graph. This separates coverage from a change in scores on commonly supported seeds. It does not isolate data age from differences in audience or sample size.
- **Scoring.** Penalizing popularity in P recovered much of the performance lost by a plain walk. Its advantage over shrunk cosine was inconclusive (−0.04 to +2.03 points). P² concentrated results on few families. For Wolf’s Rain, shrunk cosine returned Trigun, Fullmetal Alchemist, Witch Hunter Robin and Ergo Proxy. P² returned Death Note, Attack on Titan, Fullmetal Alchemist Brotherhood and Spirited Away. This finding concerns the dense normalized overlap walk. A sparse learned user graph could behave differently.
- **Complementarity.** Hybrid plus shrunk cosine gained 8.63 points over equal-budget Hybrid (95% interval +6.59 to +10.77). The penalized walk is nearly tied. Keep both for whole-list scoring. Test nDCG@10 and Recall@10 using the same frozen reranker and input checks on each complete 120-item pool. No system default changed.

The supervisor independently regrouped the raw histories and reconstructed all ten new ordered top-100 list hashes with NumPy, then checked the metrics against the raw suggestion file. The graph replay took 38 seconds on this checkout including source loading. Results are exploratory. The 2022 community proxy misses newer titles and shares audience biases with the ratings. No external holdout, temporal split or reader satisfaction claim.

## Next experiments and proposed architecture

2026-12-16 · Saved research direction. The [current default](ranking-heads.md#experimental-default) still reranks Hybrid’s 100. The 81.45% result measures candidate coverage only. The diagram shows the proposed end-to-end comparison. Choose one collaborative retriever per arm. Combining their outputs would require a separate experiment.

```mermaid
flowchart TD
    Q[Resolve reference and constraints] --> H[Hybrid metadata and semantic retrieval]
    Q --> C[Collaborative retrieval]
    H --> B[Preserve first 100 families]
    C --> N[Up to 20 eligible new families]
    B --> U[Deduplicated candidate union]
    N --> U
    U --> J[Jina synopsis score]
    U --> M[Metadata and quality features]
    U --> A[Proposed audience score and support]
    J --> F[MLP fusion]
    M --> F
    A -. separate feature experiment .-> F
    F --> T[Top 10]
```

1. **Test the longer lists with frozen fusion.** [Completed](union-replay.md#results) on 119 requests. Prioritize step 3 next. Compare Hybrid 120 with Hybrid 100 plus 20 from shrunk cosine or the popularity-penalized walk. Preserve Hybrid 100 as a reference. Match actual candidate budgets on cold starts. Check prompt lengths, marker counts, ordering, missing synopses and native score parity before scaling. Measure paired nDCG@10, Recall@10, diversity, latency and memory. Trace displaced recommendations and score changes among retained titles.
2. **Compare additional retrieval methods.** Prioritize EASE and further RP³β-style popularity penalties. Then test selective item → user → user → item neighborhoods, implicit alternating least squares, Turbo-CF and LightGCN. Keep GF-CF as a later control. Use the same cleaned graph, eligibility and budget. Report both standalone and incremental coverage. Defer sequential models until event order is trustworthy.
3. **Isolate the value of collaborative features.** On identical ordered lists compare frozen fusion, a retrained baseline and a retrained MLP with collaborative similarity, shared support and an availability flag. Keep Jina frozen. Fit only on permitted training families, check overlap with evaluation supervision and give any teacher the same evidence. Treat missing support as unknown. The archive cannot supply interaction age.
4. **Keep personalization separate.** Use [all positive cosine voters](profile-replay.md) as the three-favorite baseline. Vary neighborhood size and tie order, count eligible unseen votes and report underfilled lists. A single anonymous reference supplies much less information.

Require independent reproduction of the decisive cases and metrics. Reserve fresh evaluation groups for confirmation. Historical community suggestions and held-out likes remain distinct proxies. See the [evaluation protocol](golden-dataset.md#operational-evaluation-without-human-labels).
