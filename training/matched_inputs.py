"""Exact F4 presentation shared by teacher, listwise scoring and fitting."""

from itertools import permutations

from evals.retrieval.matched import SLOTS, verify_payload

_USER = "<|im_start|>user\n"
_SUFFIX = {
    "q35": "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "light-lw": "<|im_end|>\n<|im_start|>assistant\n",
}
# A leading bracket merges with A in the cached LightOn tokenizer.
_SEPARATOR = " >"


def teacher(text):
    """The teacher receives the same user message without decoder tokens."""
    verify_payload(text, text)
    return text


def _ids(tok, text):
    return tok.encode(text, add_special_tokens=False)


def label_ids(tok):
    labels = [_ids(tok, c) for c in SLOTS]
    if any(len(x) != 1 for x in labels) or len({x[0] for x in labels}) != 4:
        raise ValueError("Expected four distinct single-token labels")
    return [x[0] for x in labels]


def separator_ids(tok):
    tokens = _ids(tok, _SEPARATOR)
    if not tokens:
        raise ValueError("Missing LightOn separator")
    return tokens


def _reserve(tok, model, suffix_ids):
    """Verify choice boundaries including the assistant prefix and fixed punctuation."""
    labels = dict(zip(SLOTS, label_ids(tok), strict=True))
    sep = separator_ids(tok) if model == "light-lw" else []
    count = 4 if sep else 1
    for order in permutations(SLOTS, count):
        expected = [labels[order[0]]]
        for c in order[1:]:
            expected.extend([*sep, labels[c]])
        if _ids(tok, _SUFFIX[model] + _SEPARATOR.join(order)) != suffix_ids + expected:
            raise ValueError("Label token merged with adjacent text")
    return count + (count - 1) * len(sep)


def encode(tok, text, model, limit=32768):
    """Return prompt IDs. Reserve room for all choices without truncating evidence."""
    if model not in _SUFFIX:
        raise ValueError("Unsupported decoder")
    suffix = _SUFFIX[model]
    prompt = _USER + teacher(text) + suffix
    ids = _ids(tok, prompt)
    suffix_ids = _ids(tok, suffix)
    if not suffix_ids or ids[-len(suffix_ids) :] != suffix_ids:
        raise ValueError("Unexpected assistant boundary")
    if type(limit) is not int or len(ids) + _reserve(tok, model, suffix_ids) > min(
        limit, getattr(tok, "model_max_length", limit)
    ):
        raise ValueError("Insufficient context for full prompt and choices")
    decoded = tok.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if decoded != prompt:
        raise ValueError("Tokenization changed presented evidence")
    return ids
