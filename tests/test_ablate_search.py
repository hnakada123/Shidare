#!/usr/bin/env python3
import unittest
import tool_imports  # noqa: F401  tools/ を import 経路に入れる
from ablate_search import exact_score, score_gap


class AblationTests(unittest.TestCase):
    def test_deep_mate_overrides_shallow_cp_and_bounds_are_not_exact(self):
        result = exact_score(['info depth 2 score cp 30 pv 7g7f',
                              'info depth 3 score cp 400 lowerbound pv 7g7f',
                              'info depth 4 score mate -5 pv 7g7f'])
        self.assertEqual(result, dict(kind='mate', value=-5, depth=4))
        self.assertIsNone(score_gap(result, dict(kind='cp', value=50)))

    def test_primary_line_perspective_and_missing_score(self):
        score = exact_score(['info depth 3 multipv 1 score cp -50 pv 7g7f',
                             'info depth 4 multipv 2 score cp 120 pv 2g2f'])
        self.assertEqual(score['value'], -50)
        self.assertEqual(score_gap(score, dict(kind='cp', value=-500)), 450)
        self.assertIsNone(exact_score(['info depth 3 score cp 50 upperbound']))
        self.assertEqual(exact_score(['info depth 6 score mate + pv 7g7f']),
                         dict(kind='mate', value=1, depth=6, distance_known=False))


if __name__ == '__main__':
    unittest.main()
