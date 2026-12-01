#!/usr/bin/env python3
"""Matched-depth diagnosis, score perspective and earliest-error selection."""
import sys
from pathlib import Path
import unittest
import argparse
import json
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from analyze_losses import black_cp, completed_comparison, gap, position_features, select_error
import analyze_losses


class LossAnalysisTests(unittest.TestCase):
    def test_full_game_resume_checks_cached_results(self):
        class Referee:
            def __init__(self, command):
                self.ply = 0
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def state(self, command):
                self.ply = 0 if command == 'position startpos' else self.ply + 1
                side = 'b' if self.ply % 2 == 0 else 'w'
                return dict(side=side, outcome='none', legal={'7g7f', '3c3d', '2g2f', '8c8d'},
                            sfen=f'4k4/9/9/9/9/9/9/9/4K4 {side} - {self.ply + 1}')
        class Teacher:
            identity = ['id name fixture']
            def __init__(self, *args):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def send(self, command):
                pass
        def diagnosis(teacher, referee, request, args):
            return dict(request, status='compared', cp_loss=400 if request['ply'] == 1 else 100,
                        heuristic_categories=['fixture'], teacher_best_move='2g2f')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            matches = root / 'matches'
            (matches / 'games').mkdir(parents=True)
            (matches / 'manifest.json').write_text(json.dumps(dict(openings_sha256='opening-hash')))
            game = dict(id='loss-b', candidate_score=0, candidate_side='b', opening_id='same-family',
                        moves=['7g7f', '3c3d', '2g2f', '8c8d'], final_sfen='4k4/9/9/9/9/9/9/9/4K4 b - 5',
                        events=[dict(engine='candidate', applied=True, ply=1), dict(engine='candidate', applied=True, ply=3)])
            (matches / 'games/loss-b.json').write_text(json.dumps(game))
            engine = root / 'engine'
            engine.write_text('fixture')
            args = argparse.Namespace(matches=matches, teacher=engine, referee=engine, option=[],
                                      nodes=10, compare_nodes=20, compare_depth=4, threshold=300, regressions=50,
                                      workers=1, output=root / 'analysis')
            with patch.object(analyze_losses, 'Teacher', Teacher), patch.object(analyze_losses, 'Referee', Referee), \
                    patch.object(analyze_losses, 'diagnose_position', side_effect=diagnosis) as analyze:
                result = analyze_losses.run(args)
                self.assertEqual(result['candidate_positions'], 2)
                self.assertEqual(analyze.call_count, 2)
                self.assertEqual(analyze_losses.run(args), result)
                self.assertEqual(analyze.call_count, 2)
                suite = json.loads((args.output / 'regressions.json').read_text())
                self.assertEqual(suite['positions'][0]['source_game'], 'match-opening:opening-hash:same-family')
                cached = next((args.output / 'positions').glob('*.json'))
                data = json.loads(cached.read_text())
                data['result']['cp_loss'] += 1
                cached.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, 'Cached position mismatch'):
                    analyze_losses.run(args)

    def test_portable_child_comparison_lowers_both_depths_and_flips_score(self):
        class Referee:
            def state(self, command):
                return dict(side='b' if command.startswith('position') else 'w', outcome='none',
                            legal={'B*4f', 'B*5e'})
        class Teacher:
            def send(self, command):
                if command.startswith('position'):
                    self.move = command.split()[-1]
                if command.startswith('go '):
                    self.depth = int(command.split()[2])
            def until(self, prefix, timeout):
                depth = self.depth
                if depth == 10:
                    depth = 9 if self.move == 'B*4f' else 8
                cp = -500 if self.move == 'B*4f' else 100
                return [f'info depth {d} score cp {cp} pv 5a5b' for d in range(1, depth + 1)] + ['bestmove 5a5b']
        result = analyze_losses.teacher_move_comparison(Teacher(), Referee(), 'position startpos',
                                                        ['B*4f', 'B*5e'], nodes=100, depth=10)
        self.assertEqual(result['child_depth'], 8)
        self.assertEqual(result['depth'], 9)
        self.assertEqual(result['scores']['B*4f']['value'], 500)
        self.assertEqual(result['scores']['B*5e']['value'], -100)
        self.assertEqual(result['scores']['B*4f']['pv'], ['B*4f', '5a5b'])
        self.assertEqual(result['child_searches']['B*4f'][-1]['requested_depth'], 8)
        self.assertEqual(result['child_searches']['B*5e'][-1]['requested_depth'], 8)

    def test_complete_depth_and_mate_are_not_stale_cp(self):
        lines = ['info depth 4 multipv 1 score cp 300 pv 7g7f 3c3d',
                 'info depth 4 multipv 2 score cp -150 pv 2g2f',
                 'info depth 5 multipv 1 score cp 999 lowerbound pv 7g7f',
                 'info depth 5 multipv 2 score cp -200 pv 2g2f',
                 'info depth 6 multipv 1 score mate 5 pv 7g7f',
                 'info depth 6 multipv 2 score cp -100 pv 2g2f',
                 'info depth 7 multipv 1 score cp 3000 pv 7g7f']
        result = completed_comparison(lines, ['7g7f', '2g2f'])
        self.assertEqual(result['depth'], 6)
        self.assertEqual(result['scores']['7g7f']['type'], 'mate')
        self.assertIsNone(black_cp(result['scores']['7g7f'], 'b'))
        self.assertTrue(gap(result['scores']['7g7f'], result['scores']['2g2f'])['misses_winning_mate'])
        self.assertIsNone(completed_comparison(lines, ['7g7f', '9g9f']))

    def test_black_perspective_and_forced_mates(self):
        cp = dict(type='cp', value=250)
        self.assertEqual(black_cp(cp, 'b'), 250)
        self.assertEqual(black_cp(cp, 'w'), -250)
        negative_mate = dict(type='mate', value=-3)
        other_negative_mate = dict(type='mate', value=-9)
        self.assertTrue(gap(cp, negative_mate)['avoids_losing_mate'])
        self.assertFalse(gap(other_negative_mate, negative_mate)['avoids_losing_mate'])
        self.assertIsNone(gap(cp, negative_mate)['cp_loss'])

    def test_select_first_error_and_explicit_fallback(self):
        rows = [dict(status='compared', ply=i, cp_loss=loss) for i, loss in enumerate([20, 350, 900], 1)]
        chosen, status = select_error(rows, 300)
        self.assertEqual(chosen['ply'], 2)
        self.assertEqual(status, 'first_threshold_crossing')
        chosen, status = select_error(rows, 1000)
        self.assertEqual(chosen['ply'], 3)
        self.assertEqual(status, 'no_threshold_crossing_maximum_gap')
        self.assertEqual(select_error([dict(status='no_completed_exact_comparison')], 300),
                         (None, 'no_comparable_exact_scores'))

    def test_material_includes_hands_and_promotion(self):
        sfen = '4k4/9/9/9/4+P4/9/9/9/4K4 b 2Pr 1'
        black = position_features(sfen, 'b')
        white = position_features(sfen, 'w')
        self.assertEqual(black['material_cp'], 550 + 200 - 1000)
        self.assertEqual(white['material_cp'], -black['material_cp'])
        self.assertEqual(black['hand_pieces'], 3)


if __name__ == '__main__':
    unittest.main()
