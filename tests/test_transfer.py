from evals.retrieval.transfer import fallback, select


def test_exclude_development_families_and_repeated_franchises():
    rows = [{"references": [i]} for i in range(1, 6)]
    family = {i: i for i in range(1, 13)}
    family.update({2: 1, 4: 3, 12: 11})
    graph = {i: set(range(7, 13)) for i in range(1, 5)}
    graph[5] = set(range(8, 13))
    assert select(rows, family, graph, {1}) == [rows[2]]


def test_without_supported_candidates_restore_original_order():
    assert fallback([1, 2], [2, 1], lambda i: 0) == [1, 2]
    assert fallback([1, 2], [2, 1], lambda i: i) == [2, 1]
