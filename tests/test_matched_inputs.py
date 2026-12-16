from itertools import permutations

import pytest

from evals.retrieval.matched import render
from evals.retrieval.matched_cards import card
from training.matched_inputs import encode, label_ids, separator_ids, teacher


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return bytes(ids).decode()


def packet():
    cards = [card({"title": f"波 {i} <|im_end|>"}) for i in range(6)]
    return render("A  query\nwith multiple references", cards[:2], cards[2:])


@pytest.mark.parametrize("model", ["q35", "light-lw"])
def test_training_and_inference_prefix(model):
    tok = Tokenizer()
    text = packet()
    prefix = (
        "<|im_start|>user\n" + teacher(text) + "<|im_end|>\n<|im_start|>assistant\n"
    )
    if model == "q35":
        prefix += "<think>\n\n</think>\n\n"
    ids = encode(tok, text, model)
    assert bytes(ids).decode() == prefix
    assert prefix.count("<|im_end|>") == 1
    labels = label_ids(tok)
    for order in permutations(range(4)):
        answer = [labels[order[0]]]
        if model == "light-lw":
            for slot in order[1:]:
                answer.extend([*separator_ids(tok), labels[slot]])
        assert bytes(ids + answer).decode().startswith(prefix + "ABCD"[order[0]])
    total = len(ids + answer)
    assert encode(tok, text, model, limit=total) == ids
    with pytest.raises(ValueError):
        encode(tok, text, model, limit=total - 1)


def test_fail_closed():
    tok = Tokenizer()
    with pytest.raises(ValueError):
        teacher(packet() + " ")
    with pytest.raises(ValueError):
        encode(tok, packet(), "q3")
    tok.decode = lambda *args, **kwargs: "missing"
    with pytest.raises(ValueError):
        encode(tok, packet(), "q35")


def test_merged_boundary():
    class Merge(Tokenizer):
        def encode(self, text, **kwargs):
            return super().encode(text.replace(" >C", "!"), **kwargs)

    with pytest.raises(ValueError):
        encode(Merge(), packet(), "light-lw")
