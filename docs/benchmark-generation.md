# Local synthetic recommendation benchmark

This checks the retrieval engine. The [119-list replay](ranking-heads.md#experimental-default) verifies the Jina-MLP ranking path separately.

M2 · C5 and C9–C13 · Generate 10,000 distinct requests from the [enriched research index](mal-bulk.md#build-the-local-research-index). This smoke suite measures routing, constraints, leakage and runtime. Human relevance judgments remain a separate [golden dataset](golden-dataset.md).

```sh
.venv/bin/python -m evals.retrieval.generate .tsugimi/research.sqlite .tsugimi/benchmark.jsonl
```

The generator opens SQLite read-only, writes private JSONL under the ignored directory and refuses to replace an existing output. Keep this file local because it includes catalog aliases. Retain the printed SHA-256 digests, Git revision, Python version, seed and count. Use one frozen input file for all methods. The default seed is 42. Use a fresh destination to reproduce it. Smaller samples such as `--count 400` must use positive multiples of 40. Insufficient title or tag diversity fails the build.

| Query type | Count | Check |
| --- | ---: | --- |
| Direct title | 1,500 | Hit@1 against the intended work ID |
| Like one title | 2,500 | Identify the reference and exclude its family |
| Like two titles | 1,500 | Resolve both and exclude both families |
| Like three titles | 1,000 | Resolve all three and exclude all families |
| Two or three positive constraints | 1,750 | Require every requested tag |
| Two positives and one exclusion | 1,750 | Reject the excluded tag |

Requests include the original Attack on Titan regression and the shonen/adventure example. Reference titles come from TV, movie and ONA works with at least 60 characters of description and an unambiguous printable ASCII title or alias, apart from the deliberately ambiguous Attack on Titan regression pinned to the original TV series. Multi-title seeds share a tag. Shared two-token alias prefixes disqualify a combination. This heuristic can miss spin-offs or reject unrelated titles. A two- or three-tag combination requires at least ten supporting titles in the catalog. Exclusions must remove at least one candidate and leave at least ten. Family deduplication may reduce the final count.

Each row has a text-derived `qid`, `query`, `task`, `kind`, `split`, `references`, `include` and `exclude`. Only pass the query text and medium to retrieval. Expected references and normalized tags are evaluation inputs. Never use references as positive judgments for similarity. For the existing blind review pipeline, export only qid, query, task, kind and split. Collect independent graded relevance judgments before reporting nDCG. Generated templates and tag co-occurrences do not measure the distribution of actual user requests.

On the 2026-12-14 enriched catalog, two runs produced identical outputs under Python 3.14.4. Database digest `55b126ce7812c72c880e3e0b82ae4c4884c988ddf44774f0e6f4282a44398d9c`. Query digest `120af03df1bd71c8d52392638c8ff9b7b4ca9f5325d518a6ce0181fa63961f1d`.

## Run the structural checks

```sh
.venv/bin/python -m evals.retrieval.benchmark .tsugimi/research.sqlite .tsugimi/benchmark.jsonl --workers 4
```

Omit --workers for serial execution. Each worker holds one catalog in memory. Use a stable catalog for the entire run. Counters report affected requests. Zero-count failures are omitted. Review failure_examples by qid. Check lookup misses, parsing, empty lists, reference leakage, repeated families, constraint violations, upcoming labels and preview limits. The ranker and checks share inferred family IDs, so review known franchise examples independently. A successful structural run cannot establish ranking quality. The templates were available during parser development.
