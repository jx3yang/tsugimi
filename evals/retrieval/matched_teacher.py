"""Offline teacher decision gate. Keep original ballots for independent audit."""

import json

from .matched import SLOTS, canonical, fingerprint, validate_ballot, verify_payload

Label = tuple[list[str], dict[str, int]]


def _align(presentations) -> list[Label | None]:
    seen = set()
    labels: list[Label | None] = []
    for index, (text, answer) in enumerate(presentations):
        abstained = isinstance(answer, dict) and answer.get("abstain") is True
        if abstained:
            verify_payload(text, text)
            if answer != {"digest": fingerprint(text), "abstain": True}:
                raise ValueError("Invalid abstention")
        else:
            validate_ballot(text, answer)
        data = json.loads(text)
        choices = [canonical(c) for c in data.pop("candidates")]
        if index == 0:
            shared = canonical(data)
            slots = dict(zip(choices, SLOTS, strict=True))
        if canonical(data) != shared or len(slots) != 4 or set(choices) != slots.keys():
            raise ValueError("Expected the same request and four distinct cards")
        if text in seen:
            raise ValueError("Repeated presentation")
        seen.add(text)
        if abstained:
            labels.append(None)
            continue
        local = dict(zip(SLOTS, choices, strict=True))
        order = [slots[local[s]] for s in answer["order"]]
        grades = {slots[c]: answer["grades"][s] for s, c in local.items()}
        labels.append((order, grades))
    return labels


def decide(first, second, third=None):
    """Accept (text, answer) pairs. Return usable labels in first-presentation slots.

    Abstention requires exactly the payload digest and abstain=true. A dispute
    withholds both ballots until an independent third presentation is supplied.
    Its decision then replaces both disputed labels.
    """
    a, b, *extra = _align([first, second] if third is None else [first, second, third])
    accepted: list[Label] = []
    if a is None or b is None:
        status = "abstained"
    elif a[0][0] != b[0][0] or any(abs(a[1][s] - b[1][s]) >= 2 for s in SLOTS):
        status = "needs_adjudication"
    else:
        status = "agreed"
        accepted = [a, b]
    if third is not None:
        if status != "needs_adjudication":
            raise ValueError("Unexpected adjudicator")
        verdict = extra[0]
        if verdict is None:
            status = "abstained"
        else:
            status = "adjudicated"
            accepted = [verdict]
    return {
        "status": status,
        "orders": [o for o, g in accepted],
        "grades": [g for o, g in accepted],
    }
