import pytest

from evals.retrieval.listwise_metrics import compare

ORIGINAL = [4, 1, 3, 2]
FAMILY = {1: 1, 2: 2, 3: 3, 4: 4, 5: 1}


def test_reverse_ballots_cancel_in_original_order():
    ballots = [ORIGINAL, ORIGINAL[::-1]]
    result = compare(ORIGINAL, ballots, {}, FAMILY)
    assert result["consensus"] == ORIGINAL
    assert result["mean_pairwise_kendall_tau"] == -1
    assert result["top3_overlap"] == pytest.approx(2 / 3)
    assert result["observed_vote_ndcg_before"] is None
    assert result["observed_vote_ndcg_after"] is None


def test_all_pairs_and_family_vote_recovery():
    better = [1, 4, 3, 2]
    result = compare(ORIGINAL, [ORIGINAL, better, better], {5: 9}, FAMILY)
    assert result["consensus"] == better
    assert result["mean_pairwise_kendall_tau"] == pytest.approx(7 / 9)
    assert result["top3_overlap"] == 1
    assert result["observed_vote_ndcg_before"] == pytest.approx(0.63092975357)
    assert result["observed_vote_ndcg_after"] == 1


def test_single_ballot_and_short_lists():
    result = compare([1, 2], [[2, 1]], {2: 0}, FAMILY)
    assert result["consensus"] == [2, 1]
    assert result["mean_pairwise_kendall_tau"] is None
    assert result["top3_overlap"] is None
    assert result["observed_vote_ndcg_before"] is None
    assert compare([1, 2], [[1, 2], [2, 1]], {}, FAMILY)["top3_overlap"] == 1


@pytest.mark.parametrize(
    "original,ballots",
    [
        ([], [[]]),
        ([1], []),
        ([1, 1], [[1, 1]]),
        ([1, 5], [[5, 1]]),
        ([1, 6], [[1, 6]]),
        ([1, 2], [[1]]),
        ([1, 2], [[1, 1]]),
        ([1, 2], [[2, 3]]),
        ([1, 2], [[True, 2]]),
    ],
)
def test_reject_invalid_slates(original, ballots):
    with pytest.raises(ValueError):
        compare(original, ballots, {}, FAMILY)
