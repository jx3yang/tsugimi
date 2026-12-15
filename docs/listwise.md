# Listwise anime ranking

M2 · C5, C10–C12. Run [the local experiment](../evals/retrieval/listwise.py) with [Qwen3 8B Q4_K_M](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/7c41481f57cb95916b40956ab2f0b139b296d974) and [llama.cpp b13269](https://github.com/ggml-org/llama.cpp/releases/tag/b13269). This is an offline reranker. It returns relative preferences within a fixed list. It cannot find missing candidates or establish absolute relevance when every candidate is weak.

## Reproduction

The default CUDA backend requires an NVIDIA device accessible to the running process, compatible drivers and room for all model layers. Use --device cpu explicitly for a CPU run. The CUDA path verifies the layer count and device buffer in the runtime log on each ballot. If a sandbox rejects GPU access, check device visibility in the authorized execution environment.

Use the [private catalog and hybrid index](semantic-evaluation.md), the semantic Python extra, Linux x86-64 and OpenMP. The explicit --fetch flag provisions the runtime (about 848 MB for CUDA 12.8 or 24 MB for CPU) and 5,027,783,488 bytes of model weights, verifying SHA-256. Omit it for offline use. The prior 1.5B model is unnecessary. Keep runtime libraries in a trusted directory. See [local OpenMP setup](teacher.md#structured-local-teacher) if needed.

```sh
py=.venv/bin/python
db=.tsugimi/research.sqlite
graph=.cache/ratings/anime_anime.csv
"$py" -m evals.retrieval.listwise "$db" .tsugimi/listwise-aot.json \
    --query 'i want some animes like attack on titan' --limit 10 --graph "$graph" --fetch
"$py" -m evals.retrieval.listwise "$db" .tsugimi/listwise-control.json \
    --pairs .tsugimi/teacher-input.jsonl --graph "$graph"
```

Use fresh output paths. Omit --graph to skip the [archived vote diagnostic](feedback-sources.md). The pairs input follows the [pointwise format](teacher.md), with exactly one request per file. For the control probe, use reference 32996 with candidate IDs 42392, 202696, 41698, 41658, 203518, 20330 and 11360 in that order. The last two are off-topic controls. Check whether they fall below the five plausible matches in both orders. Keep this diagnostic separate from the actual hybrid top ten.

## Scoring and checks

- Use two to ten candidates. Reject the seed franchise and repeated families. The model receives the original request and all titles, genres, tags, format, year and synopsis prefixes together. Reference descriptions share an 800-character budget. Each candidate gets up to 480 characters. Each card has at most twelve genres and ten additional tags. Prioritize query mentions and tags shared across the reference and candidate sides. Use a stable hash to break ties and avoid alphabetical truncation.
- Shuffle the candidate list using seed 42. Assign A through J by position and rerun with the list reversed and letters reassigned. Exclude retrieval ranks, similarity scores, community feedback and internal IDs. The 4,096-token context uses greedy decoding without a reasoning trace. A grammar restricts each generation to a permutation, then the parser checks completeness. Missing inputs, overlong prompts or invalid outputs should fail the run. Each inference has a ten-minute timeout.
- Compare the two orders with Kendall's tau and the fraction of top-three results in common. Combine rankings by minimum rank sum, breaking ties by the original order. Even a model copying the input can yield an unchanged consensus. Inspect the individual ballots. Restore the original upcoming slots after consensus. Diagnostics distinguish unconstrained consensus from final placement.
- Read votes only after ranking. For one reference, use the highest observed family gain from edges with three or more recommendations. Report vote recovery at ten separately from human evaluation. A small probe cannot justify changing defaults. Never export these relative rankings as human grades.

The report contains local titles, fingerprints, ballot timings, the candidate order, both rankings and final placement. Keep it in ignored storage. For a larger comparison freeze a separate set of requests, use the same candidates across methods, collect independent judgments and measure paired nDCG@10 alongside order sensitivity and latency.

## Local diagnostics on 2026-12-14

On the RTX 5060 Laptop GPU, llama.cpp reported all 37 layers offloaded in both control passes. Each pass starts a new process and loads the model. The measured 33.72 and 50.70 seconds include launch, loading and decoding. These timings do not predict warm server latency.

On the seven fixed candidates, K-On! moved from second to sixth when the order flipped. Nichijou moved from seventh to fifth. The two top threes had no overlap and Kendall's tau was −0.333. The diagnostic failed. Combining both rankings left K-On! above The Promised Neverland. Exclude these results from training labels and human judgments.

On the live hybrid ten, the same GPU offloaded 37/37 layers in each pass (20.18 and 8.66 seconds). The ballots were exact reversals with Kendall's tau −1 and no top-three overlap. Every rank sum tied, preserving hybrid nDCG@10 of 0.8226 by construction. Reject this teacher for distillation. A single query offers no evidence for generalizing this score.
