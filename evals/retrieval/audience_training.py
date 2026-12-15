"""Generate local synthetic multi-title training requests from supported co-likes."""

from collections import Counter
from collections.abc import Iterator
from itertools import combinations, zip_longest
from math import prod
from random import Random

from tsugimi.ingest import normalize
from tsugimi.recommend import Ranker

from .colikes import CoLikes

_PROMPTS = (
    "What else would fans of {} watch?",
    "Which anime do people who liked {} also enjoy?",
    "I loved {}. What other anime do their fans rate highly?",
    "Suggest something popular with viewers who enjoyed {}.",
    "What anime would you recommend to someone who liked {}?",
    "Which shows appeal to the same audience as {}?",
    "I'm a fan of {}. What else might I enjoy?",
    "Recommend another anime that fans of {} would like.",
)


def _graph(
    engine: Ranker, held: set[int], index: CoLikes
) -> dict[int, dict[int, float]]:
    # One recognizable anchor per eligible family, preferring TV works.
    choices: dict[int, tuple[bool, int]] = {}
    for i in index._positions:
        if i not in engine.works or i in engine.upcoming or engine.family[i] in held:
            continue
        work = engine.works[i]
        title = work["title"]
        if (
            work["format"] not in {"TV", "MOVIE", "ONA"}
            or len(title) > 80
            or not title.isprintable()
            or engine.aliases.get(normalize(title)) != {i}
        ):
            continue
        group = engine.family[i]
        choice = (work["format"] != "TV", i)
        choices[group] = min(choices.get(group, choice), choice)
    graph: dict[int, dict[int, float]] = {i: {} for _, i in sorted(choices.values())}
    for i, j in combinations(graph, 2):
        if score := index.score(i, j):
            graph[i][j] = graph[j][i] = score
    return graph


def _seeds(graph: dict[int, dict[int, float]], rng: Random):
    # Form supported edges and triangles. Round-robin the anchors.
    neighbors = {
        i: sorted(
            (j for j, s in edges.items() if s >= 0.035), key=lambda j: (-edges[j], j)
        )
        for i, edges in graph.items()
    }
    anchors = sorted(graph)
    rng.shuffle(anchors)
    seen = set()
    for round_ in zip_longest(*(neighbors[i] for i in anchors)):
        for i, j in zip(anchors, round_, strict=True):
            if j is None or (key := tuple(sorted((i, j)))) in seen:
                continue
            seen.add(key)
            yield [i, j]
            common = set(neighbors[i]).intersection(neighbors[j])
            for k in sorted(common, key=lambda k: (-graph[i][k] * graph[j][k], k)):
                triple = tuple(sorted((i, j, k)))
                if triple not in seen:
                    seen.add(triple)
                    yield [i, j, k]
                    break


def generate(
    engine: Ranker,
    held: set[int],
    index: CoLikes,
    limit: int = 6000,
    *,
    exposure_cap: int | None = None,
) -> Iterator[dict]:
    """Emit synthetic requests with weak audience contrasts, never human grades."""
    if limit < 1:
        raise ValueError("Expected a positive limit")
    rng = Random(42)
    graph = _graph(engine, held, index)
    seen: set[str] = set()
    exposures: Counter[int] = Counter()
    for refs in _seeds(graph, rng):
        common = set.intersection(*(set(graph[i]) for i in refs))
        if exposure_cap is not None:
            common = {i for i in common if exposures[i] < exposure_cap}
        if len(common) < 8:
            continue
        gains = {j: prod(graph[i][j] for i in refs) ** (1 / len(refs)) for j in common}
        ranked = sorted(common, key=lambda j: (-gains[j], j))
        ids = ranked[:3] + [ranked[3 + n * (len(ranked) - 4) // 4] for n in range(5)]
        pairs = [
            (a, b)
            for a, b in combinations(ids, 2)
            if gains[a] - gains[b] >= max(0.01, 0.2 * gains[b])
            and all(graph[i][a] > graph[i][b] for i in refs)
        ]
        if not pairs:
            continue
        titles = [engine.works[i]["title"] for i in refs]
        names = ", ".join(titles[:-1]) + " and " + titles[-1]
        query = rng.choice(_PROMPTS).format(names)
        key = normalize(query)
        if key in seen:
            continue
        seen.add(key)
        exposures.update(ids)
        rng.shuffle(ids)
        yield {"query": query, "references": refs, "ids": ids, "pairs": pairs}
        if len(seen) == limit:
            return
    raise ValueError("Insufficient distinct supported family sets")
