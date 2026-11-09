"""Unit tests for ranking metrics: hand-computed NDCG, P@k, and tie-aware AUC cases."""
import unittest

import numpy as np

from metrics import dcg_at_k, ndcg_at_k, precision_at_k, roc_auc


class TestNDCG(unittest.TestCase):
    def test_perfect_ranking_is_one(self):
        labels = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(ndcg_at_k(labels, scores, 10), 1.0)

    def test_hand_computed_case(self):
        # ranked relevance [1, 0, 1]: DCG = 1 + 0 + 1/log2(4) = 1.5
        # ideal [1, 1, 0]: IDCG = 1 + 1/log2(3) = 1.6309297...
        labels = np.array([1, 0, 1])
        scores = np.array([3.0, 2.0, 1.0])
        self.assertAlmostEqual(ndcg_at_k(labels, scores, 10),
                               1.5 / (1.0 + 1.0 / np.log2(3.0)), places=10)

    def test_truncation_at_k(self):
        # positive ranked below k contributes nothing
        labels = np.array([0, 0, 1])
        scores = np.array([3.0, 2.0, 1.0])
        self.assertAlmostEqual(ndcg_at_k(labels, scores, 2), 0.0)

    def test_no_positives_is_nan(self):
        labels = np.zeros(5)
        scores = np.arange(5.0)
        self.assertTrue(np.isnan(ndcg_at_k(labels, scores, 10)))

    def test_dcg_discounts(self):
        self.assertAlmostEqual(dcg_at_k([1, 1], 10), 1.0 + 1.0 / np.log2(3.0))


class TestPrecisionAtK(unittest.TestCase):
    def test_perfect_top_k(self):
        labels = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(precision_at_k(labels, scores, 2), 1.0)
        self.assertAlmostEqual(precision_at_k(labels, scores, 4), 0.5)

    def test_small_pool_penalized(self):
        # 2 positives in a 2-item pool, k=10 -> 0.2 by definition
        labels = np.array([1, 1])
        scores = np.array([0.9, 0.8])
        self.assertAlmostEqual(precision_at_k(labels, scores, 10), 0.2)


class TestAUC(unittest.TestCase):
    def test_perfect(self):
        labels = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(roc_auc(labels, scores), 1.0)

    def test_hand_computed_with_ties(self):
        # ranks: 0.1->1, 0.5/0.5->2.5 each, 0.9->4; AUC=(4+2.5-3)/(2*2)=0.875
        labels = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.5, 0.5, 0.1])
        self.assertAlmostEqual(roc_auc(labels, scores), 0.875)

    def test_all_tied_is_half(self):
        labels = np.array([1, 0, 1, 0])
        scores = np.ones(4)
        self.assertAlmostEqual(roc_auc(labels, scores), 0.5)

    def test_single_class_is_nan(self):
        self.assertTrue(np.isnan(roc_auc(np.ones(3), np.arange(3.0))))


if __name__ == "__main__":
    unittest.main()
