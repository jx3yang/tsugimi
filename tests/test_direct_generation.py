import json
from itertools import permutations

from evals.retrieval.matched import SLOTS, render
from evals.retrieval.matched_cards import card
from training.matched_generate import parse, prompt


def test_order_is_complete_without_repairs():
    for order in permutations(SLOTS):
        assert parse(", ".join(order)) == list(order)
    for invalid in [
        "D,B,C",
        "D,B,C,D",
        "D,B,C,A,A",
        "reference,D,B,C",
        "D B C A",
        "D,B,C,A and more",
        "",
    ]:
        assert parse(invalid) is None


def test_all_cards_survive_rendering():
    cards = [card({"title": t, "genres": ["Drama"]}) for t in "VWXYZ"]
    text = render("Similar?", cards[:1], cards[1:])
    lines = prompt(text).splitlines()
    assert json.loads(lines[2].split(": ", 1)[1]) == cards[:1]
    for key, line, expected in zip(SLOTS, lines[4:-1], cards[1:], strict=True):
        slot, title, metadata = line.split(" | ", 2)
        assert slot == key
        assert json.loads(metadata) | {"title": json.loads(title)} == expected
