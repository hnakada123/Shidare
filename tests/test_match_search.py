#!/usr/bin/env python3
"""Paired strength-test controls, resume/audit, clock failures, and pentanomial SPRT."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tool_imports import ROOT, TEXT
import match_search as match
from shidare_tools.match import command_and_deadline, sprt_status
from shidare_tools.stats import constrained_distribution, pentanomial_llr

ENGINE = ROOT / 'build/shidare'
REFEREE = ROOT / 'build/shidare_match_referee'


class StatisticsTests(unittest.TestCase):
    def test_constrained_multinomial_known_solution(self):
        # For these counts the mean-.5 MLE is exactly uniform: the empirical
        # probabilities are p_i * (1 + .4 * (x_i - .5)).
        counts = [8, 9, 10, 11, 12]
        distribution = constrained_distribution(counts, 0.5)
        for probability in distribution:
            self.assertAlmostEqual(probability, 0.2, places=12)
        mean = sum(i / 4 * c for i, c in enumerate(counts)) / sum(counts)
        elo = 400 * math.log10(mean / (1 - mean))
        expected = sum(c * math.log(c / 10) for c in counts)
        self.assertAlmostEqual(pentanomial_llr(counts, 0, elo), expected, places=10)

    def test_sparse_results_and_color_symmetry(self):
        for counts in ([0, 0, 0, 0, 10], [0, 20, 1, 0, 3], [0, 0, 100, 0, 0]):
            score = pentanomial_llr(counts, -5, 5)
            self.assertTrue(math.isfinite(score))
            self.assertAlmostEqual(score, -pentanomial_llr(counts[::-1], -5, 5), places=7)
            for mean in (.1, .5, .9):
                probabilities = constrained_distribution(counts, mean)
                self.assertAlmostEqual(sum(probabilities), 1, places=8)
                self.assertAlmostEqual(sum(i / 4 * p for i, p in enumerate(probabilities)), mean, places=8)
        self.assertEqual(pentanomial_llr([0] * 5, 0, 5), 0)

    def test_pairing_and_grouped_sequential_decision(self):
        games = []
        for i in range(20):
            for side in ('b', 'w'):
                games.append(dict(opening_id=str(i), candidate_side=side, group='holdout',
                                  candidate_score=1, terminal_reason='checkmate'))
        stats = match.summarize(games)
        self.assertEqual(stats['pentanomial'], [0, 0, 0, 0, 20])
        settings = dict(group='holdout', elo0=0, elo1=100, alpha=.05, beta=.05, min_pairs=20)
        self.assertEqual(sprt_status(games[:38], **settings)['status'], 'running')
        self.assertEqual(sprt_status(games, **settings)['status'], 'accepted_h1')
        with self.assertRaises(ValueError):
            match.summarize(games[:-1])

    def test_option_and_control_validation(self):
        for value in ('Threads=8', 'USI_OwnBook=true', 'X=\nquit', 'X=', '=1'):
            with self.assertRaises(ValueError):
                match.custom_options([value])
        with self.assertRaises(ValueError):
            match.custom_options(['X=1', 'X=2'])
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model with spaces.nnue'
            model.write_bytes(b'test')
            values = match.custom_options([f'EvalFile={model}'])
            eval_dir = Path(directory) / 'eval'
            eval_dir.mkdir()
            (eval_dir / 'nn.bin').write_bytes(b'weights')
            files = match.option_files({'EvalDir': str(eval_dir), 'EvalFile': 'nn.bin'})
            self.assertEqual(len(files), 1)
            self.assertEqual(files[str((eval_dir / 'nn.bin').resolve())], match.digest_file(eval_dir / 'nn.bin'))
            self.assertEqual(set(match.option_files(values)), {str(model.resolve())})
        control = dict(mode='clock', increment_ms=30, byoyomi_ms=50)
        command, deadline, available = command_and_deadline(
            control, {'b': 70, 'w': 90}, 'b', clock_tolerance_ms=10, response_timeout_ms=1000)
        self.assertEqual(command, 'go btime 70 wtime 90 binc 30 winc 30 byoyomi 50')
        self.assertEqual((deadline, available), (130, 120))  # Increment is credited after moving.


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='shidare search match ')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.openings = self.directory / 'openings.json'
        match.write_json(self.openings, {'openings': [
            {'id': 'one', 'group': 'holdout', 'moves': []},
            {'id': 'two', 'group': 'holdout', 'moves': ['7g7f', '3c3d']},
            {'id': 'three', 'group': 'holdout', 'moves': ['2g2f', '8c8d']}]})

    def run_match(self, name, controls, extra=(), engine=None, check=True):
        command = [sys.executable, '-B', str(ROOT / 'tools/match_search.py'),
                   '--engine', str(engine or ENGINE), '--baseline', str(ENGINE),
                   '--referee', str(REFEREE), '--openings', str(self.openings),
                   '--output', str(self.directory / name), '--max-plies', '6', '--workers', '1',
                   *controls, *extra]
        return subprocess.run(command, capture_output=True, **TEXT, check=check, timeout=40)

    def validate(self, name, check=True):
        return subprocess.run([sys.executable, '-B', str(ROOT / 'tools/validate_matches.py'),
                               '--output', str(self.directory / name), '--referee', str(REFEREE)],
                              capture_output=True, **TEXT, check=check, timeout=20)

    def games(self, name):
        return [match.read_json(p) for p in sorted((self.directory / name / 'games').glob('*.json'))]

    def fake(self, response):
        path = self.directory / f'fake_{response}.py'
        path.write_text('''#!/usr/bin/env python3
import sys
for raw in sys.stdin:
    line = raw.strip()
    if line == 'usi':
        print('id name Match failure fixture')
        print('option name Threads type spin default 1 min 1 max 128')
        print('option name Hash type spin default 16 min 1 max 1024')
        print('usiok', flush=True)
    elif line == 'isready':
        print('readyok', flush=True)
    elif line.startswith('go '):
''' + {'resign': "        print('bestmove resign', flush=True)\n",
       'illegal': "        print('bestmove 7g7e', flush=True)\n",
       'exit': "        sys.exit(0)\n",
       # 応答しないまま入力の終わりを待つ。眠るだけだと、Windows で起動用の cmd.exe だけが kill されたとき
       # 残った Python がパイプを持ち続ける。
       'timeout': "        sys.stdin.read()\n"}[response])
        path.chmod(0o755)
        if os.name != 'nt':
            return path
        # Windows は .py を直接実行できないので、同じ名前の .cmd から同じ Python で起動する。
        launcher = path.with_suffix('.cmd')
        launcher.write_text(f'@"{sys.executable}" -B "%~dpn0.py" %*\n')
        return launcher

    def test_all_opening_prefixes_are_legal(self):
        suite = match.load_openings(ROOT / 'tests/fixtures/search_openings.json', REFEREE)
        self.assertGreaterEqual(len(suite['openings']), 10)

    def test_controls_metrics_resume_and_audit(self):
        cases = [('nodes', ['--nodes', '64', '--threads', '1', '2']),
                 ('movetime', ['--movetime', '2', '--threads', '2']),
                 ('clock', ['--time-control', '100+20', '--threads', '1'])]
        for name, control in cases:
            with self.subTest(control=name):
                self.run_match(name, control)
                again = self.run_match(name, control)
                self.assertIn('0 pending', again.stdout)
                self.validate(name)
                for game in self.games(name):
                    self.assertEqual(game['candidate_score'], .5)
                    self.assertFalse(any(e['book_hit'] for e in game['events']))
                    for event in game['events']:
                        self.assertGreaterEqual(event['completed_depth'], 0)
                        self.assertGreaterEqual(event['nodes'], 0)
                        self.assertGreater(event['elapsed_ms'], 0)
                        self.assertIn('time' if name == 'clock' else name, event['command'])
                changed = self.run_match(name, control, ['--hash-mb', '2'], check=False)
                self.assertNotEqual(changed.returncode, 0)
                self.assertIn('frozen manifest', changed.stderr)

    def test_forfeits_are_scored_and_replayable(self):
        for response, reason in [('resign', 'resignation'), ('illegal', 'illegal_move'),
                                 ('exit', 'engine_exit'), ('timeout', 'timeout')]:
            with self.subTest(reason=reason):
                self.run_match(response, ['--movetime', '2', '--clock-tolerance-ms', '20'],
                               engine=self.fake(response))
                self.validate(response)
                for game in self.games(response):
                    self.assertEqual(game['candidate_score'], 0)
                    self.assertEqual(game['terminal_reason'], reason)
                    self.assertEqual(game['forfeit_side'], game['candidate_side'])
                    self.assertFalse(game['events'][-1]['applied'])

    def test_sprt_stops_only_after_complete_pairs_and_resumes(self):
        engine = self.fake('resign')
        options = ['--sprt', '-400', '400', '--sprt-min-pairs', '1']
        self.run_match('sprt', ['--nodes', '32'], options, engine=engine)
        report = match.read_json(self.directory / 'sprt/summary.json')
        self.assertEqual(report['sprt']['32']['status'], 'accepted_h0')
        self.assertLess(report['completed_games'], report['manifest']['expected_games'])
        self.assertEqual(report['completed_games'] % 2, 0)
        self.validate('sprt')
        self.run_match('sprt', ['--nodes', '32'], options, engine=engine)
        self.assertEqual(report, match.read_json(self.directory / 'sprt/summary.json'))

    def test_resume_rejects_corrupted_game_score(self):
        self.run_match('tamper', ['--nodes', '32'])
        path = next((self.directory / 'tamper/games').glob('*.json'))
        game = match.read_json(path)
        game['candidate_score'] = 1
        match.write_json(path, game)
        self.assertNotEqual(self.validate('tamper', check=False).returncode, 0)
        self.assertNotEqual(self.run_match('tamper', ['--nodes', '32'], check=False).returncode, 0)

    def test_requested_unknown_option_fails(self):
        result = self.run_match('option', ['--nodes', '32'],
                                ['--engine-option', 'NotAnEngineOption=1'], check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not expose requested options', result.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=ENGINE)
    parser.add_argument('--referee', type=Path, default=REFEREE)
    args, remaining = parser.parse_known_args()
    ENGINE, REFEREE = args.engine.resolve(), args.referee.resolve()
    unittest.main(argv=[sys.argv[0]] + remaining, verbosity=2)
