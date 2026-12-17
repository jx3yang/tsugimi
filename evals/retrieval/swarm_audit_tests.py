"""Sanitized controls for the independent feature and metric calculations."""

import math
from unittest import TestCase

from .swarm_audit_cf import features, measure


class ReplayTests(TestCase):
    def test_missing_and_covered_are_distinct(self):
        card = {
            "metadata": {},
            "genres": ["Dance"],
            "tags": [],
            "title": "Concert",
            "format": "TV",
        }
        works = dict.fromkeys((1, 2, 3, 4), card)
        ids = {1: 0, 2: 1, 3: 2}
        counts = {(0, 0): 100, (1, 1): 400, (2, 2): 80, (0, 1): 50, (0, 2): 9}
        rows = [{"seed": 1, "ids": [2, 3, 4]}]
        ((a, b, c),) = features(works, rows, counts, ids, True)
        self.assertEqual(a[5:], [0.0, 0.125, math.log(51)])
        self.assertEqual(b[4:], [math.log1p(80), 1.0, 0.0, 0.0])
        self.assertEqual(c[4:], [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(a[:3], b[:3])

    def test_outside_pool_counts_in_denominator(self):
        truth = {1: 2.0, 2: 4.0}
        ndcg, recall, pool = measure([1, 3], truth, {1: 1, 3: 3})
        self.assertAlmostEqual(ndcg, 2 / (4 + 2 / math.log2(3)))
        self.assertEqual((recall, pool), (0.5, 0.5))
        with self.assertRaises(ValueError):
            measure([1, 3], truth, {1: 1, 3: 1})
