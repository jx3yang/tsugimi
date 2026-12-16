# Synthetic audience preference requests

This historical co-like generator is separate from the 695 community-supported lists used to train fusion. See [current ranking design](ranking-heads.md#experimental-default).

C10–C13 · The [generator](../evals/retrieval/audience_training.py) consumes the [historical co-like cache](colikes.md) and a local research ranker. It only reads existing data. Keep the emitted requests and pairs in a private training directory.

```python
from evals.retrieval.audience_training import generate
from evals.retrieval.colikes import load
from evals.retrieval.learn import split

held, _ = split(benchmark, engine.family)
index = load(cache_path, database_path)
rows = list(generate(engine, held, index, limit=6000))
```

Here benchmark is the frozen 10,000-request smoke suite, engine is a Ranker over the matching research database and both paths are Path objects. The held set excludes the families of every single-reference benchmark seed from both sides of every training contrast. A caller assembling multiple sources must additionally remove overlaps with multi-reference tests, human holdouts and other training sources. Compare normalized query text and unordered family sets. The generator raises if there are too few supported sets.

## Selection

- Pick one unambiguous catalog title of at most 80 characters per eligible family from TV, movie and ONA works with historical evidence. Prefer TV, then smaller IDs. Exclude upcoming works.
- Build an undirected graph weighted by shrunk audience cosine. Traverse anchors in seeded round-robin order, prioritizing strong connections. Every pair among two or three reference works must score at least 0.035. A third reference must connect to both others. Each unordered set of reference families appears at most once.
- Require support from every reference for every candidate. Each edge represents at least ten shared likes. For triples, simultaneous support from one common group of viewers is unknown. The generator combines separate pair signals.
- Sort by the geometric mean of the candidate's reference scores. Keep the strongest three and five evenly spaced positions across the remainder. The resulting eight works come from distinct families outside all seed families. Shuffle candidate order deterministically.
- Prefer A over B only when every reference independently gives A a higher score, the geometric mean improves by at least 0.01 and the relative improvement is at least 20%. Leave other comparisons unjudged. Emit only requests with at least one supported preference. A lower-ranked item still has positive evidence.
- Each row has query, references, ids and pairs. Pairs contain preferred and less preferred local work IDs. Eight English templates express audience-based intent. Each request uses a distinct reference set even when templates repeat.

## Local audit

The 2026-12-14 snapshot with 1,997 held families yielded 6,000 distinct queries from 6,000 distinct reference sets spanning 357 reference families. There were 3,031 pairs of references, 2,969 triples and 126,798 candidate preference pairs. Requesting 7,000 yielded 3,531 pairs of references, 3,469 triples and 147,626 preferences before additional split checks. The audit checked every endpoint and all candidate comparisons. Run `.venv/bin/python -m pytest -q tests/test_audience_training.py` for synthetic checks.

These are weak audience labels. Historical popularity, exposure and availability bias the examples toward older shows. Evaluation against the same co-like evidence would be circular. Use independently judged requests to assess relevance and report the unique family count alongside query count.

The [expanded training pool](training-pool.md) uses the optional exposure_cap of 450 and removes benchmark overlaps after generation. This changes candidate selection and preference counts from the uncapped generator audit above.
