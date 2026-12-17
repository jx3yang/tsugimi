# Tsugimi

Tsugimi is an anime and manga search prototype. The offline demo includes five fictional works and needs no credentials or model files. The [anime recommendation experiments](#experimental-anime-ranking) run on a separate, private catalog.

![Tsugimi recommends anime like Attack on Titan and Hyouka using its tuned three-head model](docs/tsugimi-demo.gif)

*Two live searches in the local ranking studio. Each shows the top five recommendations from 100 candidates. Loading pauses are shortened. [Recorded queries and results](docs/demo.json) · [Reproduce the demo](docs/demo.md)*

## How recommendations work

The ranking studio uses **Hybrid retrieval followed by a learned three-head ranker**.

1. Resolve the reference, exclude its franchise and apply filters. Hybrid retrieves up to 100 distinct anime families using genre and tag overlap plus MiniLM similarity.
2. Score each candidate using three kinds of evidence. Metadata captures shared attributes, ratings and entry points. The fine-tuned Jina projector compares synopses. Collaborative filtering measures how much the two titles’ audiences overlap.
3. Three small neural networks combine these features. Their average score determines the order. Missing synopses and missing audience evidence have explicit indicators.

Run the exact searches from the GIF on a [prepared research checkout](#experimental-anime-ranking).

```sh
scripts/experiment --method tuned --k 5 "Anime like Attack on Titan" "Anime like Hyouka"
```

## Benchmark

**The tuned three-head model achieved the highest observed average, 0.5873 nDCG@10 and 45.21% Recall@10**, on 119 single-title development queries. All three rows use the same Hybrid 100 lists, 632 training queries, model size and training recipe. Candidate recall was 69.04%.

| Ranking features | nDCG@10 | Recall@10 |
| --- | ---: | ---: |
| Metadata + audience | 0.5601 | 43.02% |
| Metadata + audience + frozen Jina | 0.5828 | 44.04% |
| **Metadata + audience + tuned Jina** | **0.5873** | **45.21%** |

The [paired comparison](docs/semantic-tuning.md#matched-fusion-results) found a +0.0044 nDCG difference versus frozen Jina (95% interval −0.0090 to +0.0175) and a +1.17 percentage point recall difference (−0.37 to +2.73). Both intervals include zero. Historical MAL recommendations with at least three votes supply the relevance labels. The audience data are newer than the labels, and the queries have been reused during development. Reader satisfaction, multi-title searches and mood queries remain unverified.

### What does query understanding add?

The [paired benchmark](docs/incremental-understanding.md) keeps the studio's current title resolution and filters in the control. Both paths use Hybrid retrieval and the same tuned Jina and fusion models. Each path can retrieve its own top 100.

| Development check | Current studio | With proposed layer |
| --- | ---: | ---: |
| nDCG@10 on 119 title queries | 0.5873 | 0.5873 |
| Recall@10 on those queries | 45.21% | 45.21% |
| Five compliant results on constrained requests | 147/288 | 286/288 |
| Implicit requests routed to discovery | 45/48 | 48/48 |

**Format and runtime filters accounted for all 139 additional compliant pages.** The optional semantic hints changed 13 of 1,200 discovery top-five sets. The title inputs matched exactly. The new rules recovered two failed searches and one mistaken title lookup. Mood relevance remains ungraded. The experimental interpreter stays opt-in.

The [raw embedding diagnostic](docs/understanding-benchmark.md) measures the effect of removing existing capabilities. Training overlap limits the [1,000 expanded titles](docs/anime-benchmarks.md) to routing checks for the tuned system.

See the [independent replay](docs/swarm-audit.md), [training splits](docs/supervision.md), [audience controls](docs/audience-control.md) and [120-candidate retrieval experiment](docs/union-replay.md#results).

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

**Local ranking studio.** Run `scripts/experiment --studio` and open [127.0.0.1:8765](http://127.0.0.1:8765). Enter a title, multiple favorites or a mood. Each search returns one list with expandable synopses. The studio serializes requests and keeps the model loaded until Ctrl+C. Use `--studio 8776` to change the port.

The GIF and studio use `--method tuned`. Live inference needs CUDA, the private catalog and vectors, the pinned Jina release, [three projector checkpoints](docs/semantic-tuning.md), [audience graph](docs/cf-fusion.md) and three matched fusion checkpoints. These assets stay local. The public offline demo above uses fictional works.

For API clients, POST `{"query":"Anime like Hyouka","method":"tuned","k":5}` to `/v1/recommend`. Request 1–20 results. Keep the private catalog on loopback. The older CLI and API defaults remain available for reproducibility. The CLI's `--benchmark` command replays the legacy Jina-MLP benchmark. Use the [matched study commands](docs/semantic-tuning.md#matched-fusion-results) for the table above.

```sh
scripts/experiment --method tuned "give me animes like attack on titan or death note"
scripts/experiment --method tuned "animes that are chill and comfy"
scripts/experiment --find "a student who makes hina dolls sews cosplay costumes for a classmate" --k 5
```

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
