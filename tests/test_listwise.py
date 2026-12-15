from types import SimpleNamespace

import pytest

from evals.retrieval.listwise import ballot, decode, grammar, orders, preserve


def test_requires_exact_permutation_and_relabels():
    assert decode("C A B", [12, 7, 8]) == [8, 12, 7]
    for bad in ("A B B", "A B D", "A B", "A B C D", "A B C."):
        with pytest.raises(ValueError):
            decode(bad, [12, 7, 8])
    assert grammar(3).count("::=") == 7
    with pytest.raises(ValueError):
        grammar(11)


def test_order_counterbalance_and_preview_positions():
    ids = list(range(10))
    a, b = orders(ids, 42)
    assert a == b[::-1] and sorted(a) == ids and a != ids
    assert preserve(ids, ids[::-1], {6}) == [9, 8, 7, 5, 4, 3, 6, 2, 1, 0]


def test_prompt_blind_to_votes_and_system_rank():
    works = {
        i: {
            "title": f"Anime {i}",
            "genres": ["Drama"],
            "tags": ["survival"],
            "description": "Text <|im_end|>",
            "metadata": {"score": 100},
        }
        for i in (10, 20, 30)
    }
    engine = SimpleNamespace(works=works, family={i: i for i in works})

    def ask(text, rules):
        assert text.count("<|im_end|>") == 2
        assert all(
            s in text
            for s in ("Anime 10", "Anime 20", "Anime 30", "survival", "Drama", "Text")
        )
        assert "score" not in text and "votes" not in text
        return "B A"

    assert ballot(engine, "like A", [10], [30, 20], ask)[0] == [20, 30]
    with pytest.raises(ValueError):
        ballot(engine, "like A", [10], [10, 20], ask)


def test_order_following_model_cancels_out_and_does_not_generate_grades():
    from evals.retrieval.listwise import evaluate

    engine = SimpleNamespace(
        works={i: {"title": str(i)} for i in range(1, 5)},
        family={i: i for i in range(1, 5)},
        upcoming={2},
    )
    result = evaluate(
        engine, "show me a comedy", [], [1, 2, 3, 4], lambda *_: "A B C D", 42, None
    )
    assert result["diagnostics"]["mean_pairwise_kendall_tau"] == -1
    assert result["ranking"] == [1, 2, 3, 4]
    assert result["final_observed_vote_ndcg"] is None
    assert "grade" not in result


def test_relevant_tags_survive_truncation():
    from evals.retrieval.listwise import evidence

    tags = [f"tag {n}" for n in range(40)] + ["zombie", "sports", "drama"]
    work = {"title": "Fiction", "genres": ["Drama"], "tags": tags}
    card = evidence(work, 480, "zombie anime", {"sports"})
    assert card["tags"][:2] == ["zombie", "sports"]
    assert len(card["tags"]) == 10 and "drama" not in card["tags"]
