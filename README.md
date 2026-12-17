# Tsugimi

Tsugimi is an anime and manga search prototype. The offline demo includes five fictional works and needs no credentials or model files. The [anime recommendation experiments](#experimental-anime-ranking) run on a separate, private catalog.

![Tsugimi searches for anime like Attack on Titan and compares Jina-MLP and Hybrid recommendations side by side](docs/tsugimi-demo.gif)

*The [local research studio](#experimental-anime-ranking) ranks the same 100 candidates two ways. The recording shortens the loading pause.*

## How recommendations work

**Jina-MLP is the default in `scripts/experiment`.** Hybrid retrieves the candidates and remains available as a standalone baseline. The [demo and web app](#run) use the lightweight search service.

1. Resolve reference titles or interpret a discovery request. Apply supported filters and exclude the reference franchises.
2. Hybrid retrieves up to 100 distinct families using metadata overlap and MiniLM similarity. For title queries, these signals have weights of 65% and 35% before quality and entry adjustments.
3. Frozen Jina Reranker v3.5 scores the candidate synopses together. Three small neural networks combine those scores with metadata similarity, a rating bonus, an entry penalty and a missing-synopsis flag. Their mean score determines the final order.

For multiple titles, “or” takes the strongest match and “and” averages scores. Free-text requests use the query as semantic input. See [ranking design and training](docs/ranking-heads.md) for the exact rules.

## Benchmark

On **119 single-title development queries**, each method ranked the same 100 candidates per query. The [evaluation](docs/feedback-sources.md) counts a family as relevant when a linked title received at least three community recommendations. The [fusion models](docs/ranking-heads.md#fit-contract) trained on 695 separate reference families.

| Ranker | nDCG@10 | Recall@5 | Recall@10 | Recall@20 | Recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 0.3137 | 14.73% | 24.98% | 36.63% | 69.04% |
| **Jina-MLP** | **0.4300** | **21.85%** | **32.54%** | **44.89%** | 69.04% |

Jina-MLP improved nDCG@10 on 85 queries, lost on 32 and tied on two. Recall@10 increased by **7.56 percentage points**. Recall@100 stays fixed because reranking only changes the order. Multi-title and mood requests need separate benchmarks. These [community and synthetic checks](docs/golden-dataset.md) cannot establish reader satisfaction. A [separate retrieval experiment](docs/expansion.md) changes the candidate set and is excluded from this comparison.

A [matched audience-feature experiment](docs/cf-fusion.md) on these same 119 lists improved nDCG@10 from **0.4033 to 0.5636** and Recall@10 from **29.83% to 43.07%**. Both rankers used [632 rebuilt training lists](docs/supervision.md) and omitted Jina. The newer audience ratings may favor agreement with historical community recommendations. This is an offline study.

In the [three-way comparison](docs/cf-fusion.md#three-way-results), adding frozen Jina to metadata and audience features improved nDCG@10 from **0.5601 to 0.5828**. Recall@10 went from 43.02% to 44.04%, with an inconclusive interval. [Fine-tuning the shared projector](docs/semantic-tuning.md#matched-fusion-results) lifted the combined scores to **0.5873 nDCG@10 and 45.21% Recall@10**. Both gains over frozen Jina remain statistically inconclusive. The research default remains unchanged.

In a separate [collaborative retrieval study](docs/retrieval-methods.md#development-results), Hybrid’s first 100 plus 20 audience neighbors recovered **81.45%** of supported families versus **72.82%** for 120 Hybrid candidates. After [frozen Jina-MLP reranking](docs/union-replay.md#results), shrunk cosine reached 33.65% Recall@10 and the popularity-penalized walk reached 33.98% versus 32.33% for Hybrid 120. The nDCG@10 gains remain uncertain. Both options are opt-in. The [three-favorite viewer benchmark](docs/profile-replay.md) measures a different task.

Reproduce with `scripts/experiment --benchmark` on a [prepared research checkout](docs/ranking-heads.md#experimental-default). This checks all retrieved IDs and replays cached Jina scores. Add `--fresh` for live CUDA scoring.

## Run

Use Python 3.12+ with SQLite FTS5 and uv 0.13.15. From this repository run

```sh
uv sync --locked
uv run tsugimi demo
uv run tsugimi search 'Glass Harbor' --kind manga
uv run tsugimi serve
```

Open [local search](http://127.0.0.1:8000/). Try “lighthouse”, “Paper Moon” or “Glass Harbor” with different media filters. Use Ctrl+C to stop the local server. The first install needs package access. In the current workspace you can use the existing .venv/bin/tsugimi directly.

The CLI defaults to .tsugimi in the current working directory. Pass `--root PATH` before the command to use another demo directory. For a pre-rename demo, use `--root .lam`. Use a fresh run ID for each changed snapshot. The app rejects changed pages during replay.

## Verify

Run `scripts/check` for formatting, lint, type checks, tests and installation of the wheel into a temporary environment. Run `uv run python -m evals.retrieval.smoke` for the six synthetic requests. These validate the scoring code only.

See [status](docs/status.md), [engineering plan](PLAN.md) and [agent instructions](AGENTS.md).

## Experimental anime ranking

**Local ranking studio.** On the prepared research checkout run `scripts/experiment --studio` and open [127.0.0.1:8765](http://127.0.0.1:8765). Select Compare to see both lists with expandable synopses. A bare exact catalog title such as “Death Note” requests similar works. Use “anime like” for fragments and alternate spellings to avoid interpreting an unknown title as a description. Ambiguous titles can require clarification.

The studio shares the research CLI's engine and keeps the model in memory until Ctrl+C. It accepts one search at a time. Use `--studio 8776` to choose another port. For local clients, POST JSON such as `{"query":"anime like Frieren","method":"compare","k":5}` to `/v1/recommend`. Methods are `jina-mlp` (default), `hybrid` and `compare`. Request 1–20 results. Keep this private catalog on loopback.

Run these commands from a checkout with the private research assets. Quote each single-title, [multi-title](docs/ranking-heads.md#multiple-references) or [free-text discovery](docs/ranking-heads.md#free-text-discovery) request. Shortened titles such as “saiki kusuo” and “takopi” can identify a single franchise. If several entries match, the resolver prefers the first TV series when present. Use `--method hybrid` to skip Jina and the MLP, or `--compare` to show both rankings. Both rankers receive the same candidate IDs. The research catalog has unknown content ratings.

```sh
scripts/experiment "anime like Frieren"
scripts/experiment --method hybrid "anime like Frieren"
scripts/experiment --compare "give me animes like attack on titan or death note"
scripts/experiment --compare "animes that are chill and comfy"
scripts/experiment --compare "give me animes like takopi" "give me animes like my dress up darling"
scripts/experiment --find "a student who makes hina dolls sews cosplay costumes for a classmate" --k 5
scripts/experiment --compare --k 5 "anime like Attack on Titan" "anime like Cowboy Bebop"
scripts/experiment --benchmark
```

For a single unfiltered title, try `scripts/experiment --compare --pool shrunk "anime like Attack on Titan"` on a checkout with the [private audience index](docs/union-replay.md#try-a-query). It compares Jina-MLP on the original shortlist and on a list with up to 20 additional families.

Use `--find` with a title fragment or plot description to get separate spelling and semantic suggestions. Retry with a specific title for ranking. The experimental CLI also checks [reference-only records](docs/ranking-heads.md#reference-lookup) on unresolved names. This fallback and `--find` need the local Manami and MAL snapshots, MiniLM assets and Python 3.14 with `uv sync --locked --extra semantic` in the project environment.

Add `--json` for machine-readable query results. The benchmark replays cached Jina scores. Add `--fresh` to recompute them. Live Jina requests need CUDA, the private research index, pinned model files and the student environment. See [experimental setup, scope and results](docs/ranking-heads.md#experimental-default). The demo, web app, general research-search CLI and serving configuration retain their existing behavior.

## Compare retrieval methods

Run `uv run python -m evals.retrieval.demo_compare` from this checkout. It creates an isolated demo release and compares lexical retrieval, vector cosine and hybrid fusion on the same six fictional lookups. All three preserve exact aliases. The default vector encoder uses term counts to check mechanics. No benchmark of learned semantics is implied. Use `--model PATH` only with trusted local weights and the optional runtime installed.

## Rehearse a refresh

Create a local fixture in an empty temporary directory. Use the same data root throughout.

```sh
scratch=$(mktemp -d)
uv run tsugimi --root "$scratch" demo
uv run python -c 'from tsugimi.ingest import demo; import json; print(json.dumps(demo()))' > "$scratch/pages.json"
uv run tsugimi --root "$scratch" refresh-fixture "$scratch/pages.json" --run rehearsal
uv run tsugimi --root "$scratch" search lighthouse
```

An incomplete run exits with status 3. Supply the remaining pages with the same run ID. A full snapshot replaces prior membership, so omitted records disappear. Use synthetic data only. There is no network collection in this command.

See the [blind review rehearsal](docs/experiments.md#runnable-pilot-rehearsal), [refresh constraints](docs/catalog.md) and [retriever contracts](docs/retrieval.md) for details.

Try the [experimental Jev comparison](docs/experiments.md#experimental-typesafe-jev-decisions) with `uv run python -m evals.retrieval.jev_demo`. Default execution uses a local mock and requires no credential.

## Local semantic search

The optional CPU profile combines keyword and vector rankings. From the repository root, install the extra and provision verified model files once. The first two commands require download access on a fresh checkout.

```sh
uv sync --locked --extra semantic
uv run --extra semantic python scripts/fetch_minilm.py
uv run --extra semantic tsugimi demo
uv run --extra semantic tsugimi search 'plant scientist intercepts mysterious transmissions' --minilm .cache/minilm --k 1
uv run --extra semantic tsugimi serve --minilm .cache/minilm
```

The existing workspace already has these assets. After installation, use `.venv/bin/tsugimi serve --minilm .cache/minilm` without network access. Omit --minilm for lexical search. See [local model verification](docs/retrieval.md#local-minilm-trial) for the benchmark and test commands.

## Anime metadata pilot

Run `.venv/bin/tsugimi lookup 1` for a single live AniList anime lookup. No provider response is saved. For local search, the [separate metadata pilot](docs/anilist.md#offline-anime-pilot) contains 16 selected works from a pinned Manami release.

```sh
.venv/bin/tsugimi --root .tsugimi/pilot search 'Attack on Titan' --k 1
.venv/bin/tsugimi --root .tsugimi/pilot serve --minilm .cache/minilm
```

Omit --minilm for lexical search. Local embeddings use plot text when available and fall back to tags. The original demo remains in its own directory.

### Local research and blind review

Start with the [pinned archive](docs/anilist.md#offline-anime-pilot) and Python 3.14. The research commands index unclassified metadata separately from the serving catalog. Keep the database private. The plot step downloads [attributed excerpts](docs/plots.md) for the 16 selected titles only.

```sh
.venv/bin/python scripts/fetch_mal_bulk.py
.venv/bin/tsugimi research-index .cache/manami.json.zst --mal .cache/anime-dataset-2026.csv
.venv/bin/tsugimi research-search Trigun --k 1
.venv/bin/python scripts/fetch_plots.py
.venv/bin/tsugimi import-pilot .cache/manami.json.zst --plots .cache/plots.json
```

With the local MiniLM weights and semantic environment installed, rehearse [blind review](docs/annotation.md) on four synthetic plot requests. Use a new private directory per run. Retain the printed directory path to resume.

```sh
scratch=$(mktemp -d)
echo "$scratch"
.venv/bin/python -m evals.retrieval.pilot --root .tsugimi/pilot evals/retrieval/examples/plot-smoke.jsonl "$scratch/run" prepare --seed 12 --model .cache/minilm
.venv/bin/python -m evals.retrieval.annotate "$scratch/run/pool.jsonl" "$scratch/reviewer-1.tsv"
```

Visit http://127.0.0.1:8010/ locally. These examples exercise the pipeline. Keep them out of the human benchmark.

### Recommendation queries

After building the local research index, try these requests.

```sh
.venv/bin/tsugimi research-search 'i want some animes like attack on titan'
.venv/bin/tsugimi research-search 'anime like Naruto, One Piece and Bleach'
.venv/bin/tsugimi research-search 'anime that is shonen, adventure'
.venv/bin/tsugimi research-search 'fantasy and adventure anime without romance'
```

Use --lexical to replay the original BM25 behavior. A direct title query still prioritizes exact matches. Recommendation requests exclude reference franchises and show shared traits. Upcoming titles can appear in a limited number of positions. The CLI, API and browser route queries with the same [ranking rules](docs/retrieval.md#recommendation-ranking). The research catalog stays CLI-only. See the [10,000-query benchmark](docs/benchmark-generation.md) for generation and evaluation.

### Semantic search on the research catalog

After [building the research database](docs/mal-bulk.md#build-the-local-research-index) and [installing the local encoder](docs/retrieval.md#local-minilm-trial), build [catalog vectors](docs/vectors.md) once.

```sh
.venv/bin/python scripts/build_vectors.py .tsugimi/research.sqlite .cache/minilm .tsugimi/vectors.npz --workers 4
.venv/bin/tsugimi research-search 'i want some animes like attack on titan' --method hybrid
.venv/bin/tsugimi research-search 'a crew of bounty hunters chases criminals across the solar system' --method dense
```

The separate `tsugimi research-search` command defaults to metadata for local catalog inspection. Optional [Qwen theme selection](docs/enrich.md) and [cross-encoder ranking](docs/cross.md) run locally. See [comparison commands and results](docs/semantic-evaluation.md) to reproduce the tests and prepare a blind review.

### Community feedback

The [source audit and reproducible experiment](docs/feedback-sources.md) compare direct recommendations, [shared ratings](docs/collaborative.md) and [experimental model grades](docs/teacher.md). Keep these signals out of the independent [human review](docs/research-review.md).

The [learned reranker experiment](docs/learned-ranking.md) compares content, audience overlap and hybrid retrieval on separate sets of 119 and 441 reference franchises. It includes [candidate recall](docs/ceiling.md), [additional suggestion data](docs/suggestions.md) and [blind adjudication](docs/adjudication.md). The public serving path uses none of the fitted weights or private feedback archives.

The [training pool](docs/training-pool.md) includes synthetic and weakly supervised requests. The [retired experiment index](docs/retired-experiments.md) explains why earlier model comparisons and teacher labels are excluded from the current benchmark.
