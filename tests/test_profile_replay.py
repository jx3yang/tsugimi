import pytest

from evals.retrieval.profile_replay import (
    collapse,
    evaluate,
    measure,
    partition,
    rank,
    vote,
)

np = pytest.importorskip("numpy")
sparse = pytest.importorskip("scipy.sparse")


def test_family_binary_and_wrong_status():
    matrix = collapse(
        sparse.csr_matrix([[1, 1, 0, 1], [0, 0, 1, 1]]), [99, 99, 23, None]
    )
    assert matrix.toarray().tolist() == [[0, 1], [1, 0]]


def test_holdout_precedes_support_and_targets_survive():
    # One viewer qualifies, raises all columns from 9 to 10, then must disappear.
    x = sparse.csr_matrix(np.vstack((np.ones((1, 4)), np.eye(4).repeat(9, axis=0))))
    train, cases = partition(x, count=1)
    assert train.shape == (36, 4) and train.nnz == 0
    seeds, targets = cases[0]
    assert len(set(seeds)) == 3 and targets == set(range(4)) - set(seeds)
    result = evaluate(train, cases)
    assert result["unsupported_targets"] == 1
    for method in result["methods"].values():
        assert method["recall@100"] == 0 and method["empty"] == 1
    with pytest.raises(ValueError):
        partition(x, count=2)


def test_weighted_votes_and_deterministic_top_fifty():
    rows = [[1, 0, 0, 1, 0, 0]] * 50 + [
        [0, 1, 0, 0, 1, 0],
        [1, 1, 1, 0, 0, 1],
        [0, 0, 0, 0, 1, 0],
    ]
    x = sparse.csr_matrix(rows)
    seeds = np.array([0, 1, 2])
    votes = vote(x, x.tocsc(), np.diff(x.indptr), seeds)
    assert votes["all"][3:] == pytest.approx(
        [50 / np.sqrt(6), 1 / np.sqrt(6), 3 / np.sqrt(12)]
    )
    assert votes["nearest"][3:] == pytest.approx([49 / np.sqrt(6), 0, 3 / np.sqrt(12)])
    assert rank(votes["nearest"], seeds).tolist() == [3, 5]
    assert rank(np.ones(6), seeds).tolist() == [3, 4, 5]


def test_binary_metrics_consider_unreachable_targets():
    scores = measure([7, 2, 1], {7, 4})
    assert scores["recall@10"] == scores["recall@100"] == 0.5
    assert scores["ndcg@10"] == pytest.approx(1 / (1 + 1 / np.log2(3)))


def test_exact_neighbors_can_have_nothing_left_to_recommend():
    x = sparse.csr_matrix([[1, 1, 1, 0]] * 50 + [[1, 1, 0, 1]])
    seeds = np.array([0, 1, 2])
    result = vote(x, x.tocsc(), np.diff(x.indptr), seeds)
    assert not len(rank(result["nearest"], seeds))
    assert rank(result["eligible"], seeds).tolist() == [3]
