#!/usr/bin/env python3
"""HCE fitting, game separation, parser validation and candidate export."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import tune_evaluation as tune

SFEN = 'lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1'


class EvaluationTuningTests(unittest.TestCase):
    def test_game_split_keeps_all_positions_together(self):
        rows = [dict(source_game=str(game)) for game in range(10) for _ in range(3)]
        mask, held = tune.split_games(rows, .2, 5)
        self.assertEqual(len(held), 2)
        for start in range(0, len(rows), 3):
            self.assertTrue(np.all(mask[start:start + 3] == mask[start]))
        self.assertTrue(np.array_equal(mask, tune.split_games(rows, .2, 5)[0]))
        with self.assertRaises(ValueError):
            tune.split_games(rows[:3], .2, 5)

    def test_fit_recovers_known_weights_and_preserves_inactive_prior(self):
        rng = np.random.default_rng(19)
        x = rng.normal(0, 500, (200, 10))
        x[:, 9] = 0
        expected = np.linspace(.5, 1.8, 10)
        expected[9] = 1
        fitted = tune.fit_weights(x, x @ expected, 1e-8)
        np.testing.assert_allclose(fitted, expected, atol=1e-6)
        bounded = tune.fit_weights(x, 10 * x[:, 0], .001)
        self.assertTrue(np.all((bounded >= 0) & (bounded <= 4)))
        with self.assertRaises(ValueError):
            tune.fit_weights(x, x[:, 0], float('nan'))

    def test_data_rejects_bad_metadata_and_deduplicates_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.jsonl'
            row = dict(sfen=SFEN, score_cp=-123, source_game='one')
            path.write_text(json.dumps(row) + '\n' + json.dumps(dict(row, source_game='two')) + '\n')
            rows = tune.load_data(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['score_cp'], -123)
            for changes in ({'source_game': ''}, {'source_game': None}, {'score_cp': float('nan')},
                            {'score_cp': 30000}, {'perspective': 'side_to_move'}, {'sfen': SFEN + '\nquit'}):
                path.write_text(json.dumps(dict(row, **changes)) + '\n')
                with self.assertRaises(ValueError):
                    tune.load_data(path)

    def test_weight_export_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'candidate.weights'
            tune.write_weights(path, np.ones(10))
            lines = path.read_text().splitlines()
            self.assertEqual(lines[0], 'SHIDARE_HCE 1')
            self.assertEqual(tuple(line.split()[0] for line in lines[1:]), tune.FEATURE_NAMES)
            for invalid in ([1] * 9, [float('inf')] * 10, [-1] * 10):
                with self.assertRaises(ValueError):
                    tune.write_weights(path, invalid)


if __name__ == '__main__':
    unittest.main()
