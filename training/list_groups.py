"""Balanced eight-title comparisons for a pool of 100 candidates."""

from math import isfinite
from random import Random
from statistics import fmean


def groups(qid):
    # Each column is a permutation. Distinct offsets prevent duplicate
    # candidates within a prompt. Consecutive offsets connect the whole pool.
    rng = Random("list-mle-v1/" + qid)
    perm = rng.sample(range(100), 100)
    offsets = [0, 1, *rng.sample(range(2, 100), 6)]
    rng.shuffle(offsets)
    return [[perm[(j + k) % 100] for k in offsets] for j in range(100)]


def combine(qid, logits):
    totals = [0.0] * 100
    for indices, vec in zip(groups(qid), logits, strict=True):
        if len(vec) != 8 or not all(map(isfinite, vec)):
            raise ValueError("Invalid list logits")
        center = fmean(vec)
        for i, z in zip(indices, vec, strict=True):
            totals[i] += (z - center) / 8
    return totals
