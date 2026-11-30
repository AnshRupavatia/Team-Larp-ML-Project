import unittest

from loan_default.cost_sensitive import best_threshold, compare_policies


class CostPolicyTest(unittest.TestCase):
    def test_tied_scores_are_kept_together_and_approve_all_breaks_cost_ties(self):
        rows = [(1, 0.7, 0.5, 1), (0, 0.7, 0.5, 1), (0, 0.1, 0.5, 0)]
        self.assertIsNone(best_threshold(rows, 1))
        self.assertEqual(best_threshold(rows, 5), 0.7)
        results = compare_policies(rows, {"5": 0.7, "10": 0.7, "20": 0.7})
        selected, _, approve_all = results[:3]
        self.assertEqual((selected["missed_adverse"], selected["false_declines"]), (0, 1))
        self.assertAlmostEqual(selected["cost_per_1000"], 1000 / 3)
        self.assertAlmostEqual(approve_all["cost_per_1000"], 5000 / 3)
