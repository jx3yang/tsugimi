# Local audience overlap cache

C5 and C10–C13 · The [builder](../evals/retrieval/colikes.py) consumes the private [Cooper Union archive](feedback-sources.md#local-pilot), the [research catalog](mal-bulk.md) and NumPy from the semantic extra. It operates offline.

```sh
.venv/bin/python -m evals.retrieval.colikes .tsugimi/research.sqlite .cache/ratings/ratings.zip .tsugimi/colikes.npz
```

The first streaming pass verifies the source, drops all copies of repeated pairs and discards profiles with more than 200 explicit scores across the full archive. A like requires an explicit score of 8–10 and a unique local MAL mapping. Unscored views do not count. The second pass repeats these rules and increments a bounded item block for each profile. There is no persistent user matrix. Items and pairs below 10 likes are suppressed. The final private archive contains only local work IDs, eligible item counts, symmetric pair counts, a recipe and a catalog digest. Use a fresh destination after changing inputs. Loading checks alignment, symmetry, support limits and revisions. Keep counts private even after thresholding.

```python
from pathlib import Path
from evals.retrieval.colikes import load

index = load(Path(".tsugimi/colikes.npz"), Path(".tsugimi/research.sqlite"))
support = index.support(32996, 3070)
score = index.score(32996, 3070)
```

Both arguments are local work IDs. For overlap n and individual counts a and b, the score is n / sqrt(a × b) × n / (n + 50). This cosine normalizes for audience size and the final factor downweights low support. Self-pairs, unknown works and suppressed cells return zero. Missing support gives no evidence of dislike. Use content retrieval for cold starts and preserve franchise and eligibility rules. This archived signal reflects historical exposure, popularity and selection bias. Evaluate independently against graded requests.

The 2026-12-14 build took approximately 15 seconds and produced a 2.2 MiB cache with 2,916 supported works and 468,948 unordered pairs. Of those works, 2,674 have at least one supported neighbor. Of the 3,996 source works in the matched community suggestion graph before franchise filtering, 1,881 have a supported co-like neighbor and 1,478 have support for at least one observed suggestion. Pair support covers 20,284 of 45,873 observed directed suggestion edges. These are coverage checks only. Run `.venv/bin/python -m pytest -q tests/test_colikes.py` for synthetic checks.
