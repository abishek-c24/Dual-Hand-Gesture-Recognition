import struct
import unittest

import numpy as np

from gestures import dataset, features, holdout
from live import Pairer


class PipelineTest(unittest.TestCase):
    def test_feature_order(self):
        row = features([2] * 8 + [1] * 8)[0]
        self.assertEqual(row.tolist(), [2] * 8 + [1] * 16 + [10, 5, 5])

    def test_dataset_split(self):
        x, labels, groups = dataset()
        self.assertEqual(x.shape, (96500, 27))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(len(set(labels)), 15)
        self.assertEqual(len(set(groups)), 156)
        test = holdout(labels, groups)
        self.assertEqual(test.sum(), 26000)
        self.assertFalse(set(groups[test]) & set(groups[~test]))
        self.assertEqual(set(labels[test]), set(labels[~test]))

    def test_pairing(self):
        pairer = Pairer()
        right = struct.pack("<c8h", b"R", 1, 2, 3, 4, 5, 6, 7, 8)
        left = struct.pack("<c8h", b"L", 1, 2, 3, 4, 5, -6, 7, 8)
        self.assertIsNone(pairer.accept("R", right[:-1], 0))
        self.assertIsNone(pairer.accept("R", b"HAND:R", 0))
        self.assertIsNone(pairer.accept("L", right, 0))
        self.assertIsNone(pairer.accept("R", right, 1))
        self.assertIsNone(pairer.accept("L", left, 1.2))
        self.assertEqual(pairer.accept("R", right, 1.25),
                         [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, -6, 7, 8])
        self.assertIsNone(pairer.accept("L", left, 1.26))
