#!/usr/bin/env python3
"""External-teacher controls, MultiPV sampling and immutable shard resume."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tool_imports import ROOT
import generate_teacher_batch as batch
from generate_openings import candidates
from compare_legal_moves import reference_moves
import generate_teacher as teacher

ENGINE = ROOT / 'build/shidare'
REFEREE = ROOT / 'build/shidare_match_referee'


class StrengthToolsTests(unittest.TestCase):
    def test_sample_phases_are_reproducible_and_cover_both_sides(self):
        for interval in (1, 2, 4, 7):
            for seed in (0, 2026, 81000):
                offsets = [teacher.sampling_offset(seed, game, interval) for game in range(3 * interval)]
                self.assertEqual(offsets, [teacher.sampling_offset(seed, game, interval)
                                           for game in range(3 * interval)])
                for start in range(0, len(offsets), interval):
                    self.assertEqual(sorted(offsets[start:start + interval]), list(range(interval)))
        self.assertEqual(teacher.sampling_offset(2026, 99, 1), 0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for interval in (1, 2, 4):
                outputs = []
                for repetition in range(2):
                    output = root / f'samples-{interval}-{repetition}.jsonl'
                    args = teacher.argument_parser().parse_args([
                        '--engine', str(ENGINE), '--referee', str(REFEREE), '--output', str(output),
                        '--depth', '1', '--games', '4', '--plies', '10', '--random-plies', '2',
                        '--sample-every', str(interval), '--seed', '81000'])
                    report = teacher.generate(**vars(args))
                    rows = [json.loads(line) for line in output.read_text().splitlines()]
                    offsets = report['sampling']['game_offsets']
                    self.assertEqual(report['sampling']['phase_policy'], 'seeded_phase_cycle_v1')
                    self.assertEqual(len(rows), 32 // interval)
                    self.assertEqual(report['statistics']['accepted_b'], 16 // interval)
                    self.assertEqual(report['statistics']['accepted_w'], 16 // interval)
                    self.assertEqual(report['statistics']['sampled'], len(rows))
                    for row in rows:
                        game = int(row['source_game'].rsplit('game', 1)[1])
                        ply = int(row['sfen'].split()[3]) - 1
                        self.assertEqual((ply - args.random_plies) % interval, offsets[game])
                    outputs.append(output.read_bytes())
                self.assertEqual(outputs[0], outputs[1])

    def test_independent_static_scoring_excludes_games_and_mirrors(self):
        try:
            import score_teacher
        except ImportError:
            self.skipTest('NumPy is required for teacher scoring')
        original = '3k5/9/9/9/6P2/9/9/9/5K3 b - 12'
        reflected = '5k3/9/9/9/2P6/9/9/9/3K5 b - 87'
        black = '4k4/9/9/9/9/9/9/9/4K4 b P 1'
        white = '4k4/9/9/9/9/9/9/9/4K4 w P 1'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            excluded, data = root / 'excluded.jsonl', root / 'test.jsonl'
            excluded.write_text(json.dumps(dict(sfen=original, source_game='train', score_cp=100)) + '\n')
            samples = [(black, 'train'), (reflected, 'mirror'), (black, 'test-b'),
                       (white, 'test-w'), (black, 'duplicate')]
            data.write_text(''.join(json.dumps(dict(sfen=sfen, source_game=game, score_cp=100)) + '\n'
                                    for sfen, game in samples))
            args = argparse.Namespace(engine=ENGINE, referee=REFEREE, eval_file=None,
                                      data=[data], exclude=[excluded], output=root / 'report.json')
            report = score_teacher.run(args)
            self.assertEqual(report['metrics']['all']['positions'], 2)
            self.assertEqual(report['metrics']['all']['sign_accuracy'], 1)
            self.assertEqual(report['metrics']['all']['mean_side_to_move_error_cp'], 12)
            self.assertEqual(report['skipped'], dict(overlapping_game=1, overlapping_position_or_mirror=1,
                                                    duplicate_position_or_mirror=1))

    def test_teacher_filters_and_black_perspective(self):
        class FakeReferee:
            def __init__(self, command):
                self.index = 0
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def state(self, command):
                if command.startswith('move '):
                    self.index += 1
                side = 'b' if self.index % 2 == 0 else 'w'
                rank = '4p4' if self.index == 2 else '9'
                return dict(side=side, outcome='none', legal={'5e5d'},
                            sfen=f'4k4/9/9/{rank}/4P4/9/9/9/4K4 {side} - {self.index + 1}')
        class FakeTeacher:
            identity = ['id name fixture']
            def __init__(self, *args):
                self.index = 0
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def send(self, command):
                pass
            def analyze(self, *args):
                targets = [(1, 100), (4, 3000), (4, 100), (4, 100), None, (4, -120)]
                target = targets[self.index]
                self.index += 1
                return '5e5d', dict(depth=target[0], score_cp=target[1]) if target else None
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'teacher.jsonl'
            args = teacher.argument_parser().parse_args([
                '--engine', str(ENGINE), '--referee', str(REFEREE), '--output', str(output),
                '--games', '1', '--plies', '6', '--random-plies', '0', '--sample-every', '1',
                '--min-depth', '4', '--max-score', '2000', '--skip-capture-targets'])
            with patch.object(teacher, 'Teacher', FakeTeacher), patch.object(teacher, 'Referee', FakeReferee):
                report = teacher.generate(**vars(args))
            self.assertEqual([json.loads(line)['score_cp'] for line in output.read_text().splitlines()], [-100, 120])
            self.assertEqual(report['statistics']['accepted'], 2)
            for reason in ('below_min_depth', 'outside_score_range', 'capture_or_promotion', 'missing_exact_cp'):
                self.assertEqual(report['statistics'][reason], 1)

    def test_independent_move_parser_rejects_unknown_commands(self):
        class Engine:
            send = lambda self, line: None

            def until(self, side, timeout):
                return ['7g7f 2g2f P*5e 8h2b+', 'id name reference',
                        'option name Threads type spin default 1 min 1 max 8', side]
        sfen = '4k4/9/9/9/9/9/9/9/4K4 b P 1'
        self.assertEqual(reference_moves(Engine(), sfen), {'7g7f', '2g2f', 'P*5e', '8h2b+'})

        class Unsupported(Engine):
            def until(self, side, timeout):
                return ['Unknown command: moves', side]
        with self.assertRaisesRegex(ValueError, 'protocol'):
            reference_moves(Unsupported(), sfen)

    def test_sampling_requires_complete_exact_multipv_iteration(self):
        lines = ['info depth 2 multipv 1 score cp 100 pv 7g7f 3c3d',
                 'info depth 2 multipv 2 score cp 80 pv 2g2f 8c8d',
                 'info depth 3 multipv 1 score cp 200 pv 7g7f',
                 'info depth 3 multipv 2 score cp 100 lowerbound pv 2g2f',
                 'info depth 4 multipv 1 score mate 3 pv 7g7f']
        self.assertEqual(candidates(lines, 2), [('7g7f', 100), ('2g2f', 80)])
        self.assertEqual(candidates(lines, 3), [])

    def test_parallel_generation_resume_and_corrupt_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            args = batch.argument_parser().parse_args([
                '--engine', str(ENGINE), '--referee', str(REFEREE), '--output', temp,
                '--depth', '1', '--games', '2', '--plies', '8', '--random-plies', '2'])
            args.shards, args.workers = 2, 2
            result = batch.run(args)
            self.assertGreater(result['positions'], 0)
            self.assertEqual(result['shards'], 2)
            games = []
            for shard in sorted(Path(temp).glob('shard-*.jsonl')):
                games.append({json.loads(line)['source_game'] for line in shard.read_text().splitlines()})
            self.assertTrue(games[0].isdisjoint(games[1]))
            args.workers = 1
            self.assertEqual(batch.run(args), result)
            # A changed generator (including the sampling policy) must never
            # silently resume shards written by the old implementation.
            manifest_path = Path(temp) / 'manifest.json'
            original = manifest_path.read_text()
            manifest = json.loads(original)
            manifest['sources'][str(Path(teacher.__file__).resolve())] = '0' * 64
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'manifest|configuration|config|inputs|Refusing'):
                batch.run(args)
            manifest_path.write_text(original)
            shard = Path(temp) / 'shard-000000.jsonl'
            shard.write_text(shard.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'Cached shard mismatch'):
                batch.run(args)


class ProvenanceTests(unittest.TestCase):
    def test_code_fingerprint_follows_static_imports_under_tools(self):
        from shidare_tools import files
        tools = ROOT / 'tools'
        sources = files.code_fingerprint(tools / 'analyze_book_changes.py')
        # build_book は別スクリプト、book・usi は build_book の import 先、__init__ はパッケージ本体。
        for name in ('analyze_book_changes.py', 'build_book.py', 'shidare_tools/__init__.py',
                     'shidare_tools/book.py', 'shidare_tools/usi.py', 'shidare_tools/engines.py'):
            self.assertIn(str((tools / name).resolve()), sources)
        self.assertTrue(all(Path(path).is_relative_to(tools.resolve()) for path in sources))
        self.assertNotIn(str((tools / 'train_nnue.py').resolve()), sources)
        self.assertEqual(files.changed_sources(sources), [])
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'entry.py'
            script.write_text('def late():\n    from shidare_tools import stats\n')
            self.assertIn(str((tools / 'shidare_tools/stats.py').resolve()), files.code_fingerprint(script))
            self.assertEqual(files.changed_sources({str(script): '0' * 64}), [str(script)])

    def test_output_lock_refuses_a_second_holder(self):
        from shidare_tools.files import output_lock
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '.lock'
            with output_lock(path):
                with self.assertRaisesRegex(RuntimeError, 'Another generator'):
                    with output_lock(path):
                        pass
            with output_lock(path):
                pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=ENGINE)
    parser.add_argument('--referee', type=Path, default=REFEREE)
    args, rest = parser.parse_known_args()
    ENGINE, REFEREE = args.engine, args.referee
    unittest.main(argv=[sys.argv[0]] + rest)
