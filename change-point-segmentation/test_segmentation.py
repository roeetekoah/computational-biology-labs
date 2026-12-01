"""Compare the dynamic programs with all admissible partitions of tiny signals."""
import itertools
import unittest

import numpy as np

from segment import segment, segment_multi_channel


def exhaustive_cost(signal, penalty, limit):
    best = float("inf")
    for count in range(len(signal)):
        for cuts in itertools.combinations(range(1, len(signal)), count):
            ends = (0, *cuts, len(signal))
            blocks = [signal[a:b] for a, b in zip(ends, ends[1:])]
            if max(map(len, blocks)) <= limit:
                error = sum(np.square(b - b.mean(axis=0)).sum() for b in blocks)
                best = min(best, error + count * penalty)
    return best


class SegmentationTest(unittest.TestCase):
    def test_partitions_and_reported_means(self):
        rng = np.random.default_rng(29)
        for n, channels in itertools.product((1, 2, 4, 6), (1, 2, 3)):
            signal = rng.integers(-4, 5, size=(n, channels))
            for limit, penalty in itertools.product((1, 2, n + 1), (0, 1.5, 24)):
                with self.subTest(n=n, channels=channels, limit=limit, penalty=penalty):
                    if channels == 1:
                        rows, cost = segment(signal[:, 0], penalty, limit)
                    else:
                        rows, cost = segment_multi_channel(signal, penalty, limit)
                    expected = exhaustive_cost(signal, penalty, limit)
                    self.assertAlmostEqual(float(cost), expected)
                    next_start, fitted_cost = 1, (len(rows) - 1) * penalty
                    for start, end, *means in rows:
                        start, end = int(start), int(end)
                        self.assertEqual(start, next_start)
                        self.assertTrue(1 <= end - start + 1 <= limit)
                        block = signal[start - 1:end]
                        np.testing.assert_allclose(means, block.mean(axis=0))
                        fitted_cost += np.square(block - means).sum()
                        next_start = end + 1
                    self.assertEqual(next_start, n + 1)
                    self.assertAlmostEqual(fitted_cost, expected)
