#!/usr/bin/env python3
"""Leaf labels must follow legal diagnostic PVs and preserve source-game splits."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

from tool_imports import ROOT
try:
    import generate_leaf_teacher as leaf
except ImportError:
    leaf = None

ENGINE = ROOT / 'build/shidare'
REFEREE = ROOT / 'build/shidare_match_referee'
SKIP_ENGINE = False
ROOT_SFEN = '4k4/9/9/4p4/4P4/9/9/9/4K4 b - 1'
LEAF_SFEN = '4k4/9/9/4P4/9/9/9/9/4K4 w P 2'


@unittest.skipIf(leaf is None, 'NumPy is needed for canonical NNUE position keys')
class LeafTeacherTests(unittest.TestCase):
    def args(self, output):
        return leaf.argument_parser().parse_args(['--engine', str(ENGINE), '--teacher', str(ENGINE),
                                                  '--referee', str(REFEREE), '--output', str(output)])

    def worker(self, diagnostic=None, teacher_score=None):
        diagnostic = dict(dict(score_cp=200, leaf_score_cp=-200, pv=['5e5d'], leaf_sfen=LEAF_SFEN,
                               complete=True, terminal=False, leaf_in_check=False, nodes=12), **(diagnostic or {}))
        class Engine:
            def send(self, line):
                pass
            def until(self, prefix, timeout):
                return [prefix + json.dumps(diagnostic)]
        class Teacher:
            def send(self, line):
                pass
            def analyze(self, command, go, timeout):
                self.command = command
                return '5a4a', teacher_score if teacher_score is not None else dict(score_cp=-321, depth=8)
        class Referee:
            def state(self, command):
                if command.startswith('position '):
                    return dict(sfen=ROOT_SFEN, side='b', outcome='none', legal={'5e5d'})
                if command == 'move 5e5d':
                    return dict(sfen=LEAF_SFEN, side='w', outcome='none', legal={'5a4a'})
                raise ValueError('Illegal move')
        worker = leaf.LeafWorker.__new__(leaf.LeafWorker)
        worker.args = self.args(Path('/tmp/unused-leaf-test-output'))
        worker.engine, worker.teacher, worker.referee = Engine(), Teacher(), Referee()
        return worker

    def test_capture_leaf_relabels_white_perspective_and_keeps_lineage(self):
        worker = self.worker()
        row = worker.transform(dict(sfen=ROOT_SFEN, source_game='source-family', score_cp=-9999,
                                    source_match_game='game-b'))['row']
        self.assertEqual(row['sfen'], LEAF_SFEN)
        self.assertEqual(row['score_cp'], 321)
        self.assertEqual(row['perspective'], 'black')
        self.assertEqual(row['source_game'], 'source-family')
        self.assertEqual(row['source_match_game'], 'game-b')
        self.assertEqual(worker.teacher.command, 'position sfen ' + ROOT_SFEN + ' moves 5e5d')

    def test_rejects_incomplete_checked_terminal_and_inconsistent_pv(self):
        root = dict(sfen=ROOT_SFEN, source_game='family')
        for overrides, reason in [(dict(complete=False), 'incomplete_qsearch'),
                                  (dict(terminal=True), 'terminal_qsearch'),
                                  (dict(leaf_in_check=True), 'leaf_in_check')]:
            worker = self.worker()
            original = worker.engine.until
            worker.engine.until = lambda prefix, timeout, values=overrides, old=original: [
                prefix + json.dumps(dict(json.loads(old(prefix, timeout)[0][len(prefix):]), **values))]
            self.assertEqual(worker.transform(root)['skip'], reason)
        for overrides, error in [(dict(pv=['7g7f']), 'illegal move'),
                                 (dict(leaf_sfen=ROOT_SFEN), 'does not match'),
                                 (dict(leaf_score_cp=200), 'perspective mismatch')]:
            worker = self.worker()
            original = worker.engine.until
            worker.engine.until = lambda prefix, timeout, values=overrides, old=original: [
                prefix + json.dumps(dict(json.loads(old(prefix, timeout)[0][len(prefix):]), **values))]
            with self.assertRaisesRegex(ValueError, error):
                worker.transform(root)

    def test_bound_only_and_mate_teacher_values_are_not_labels(self):
        class Teacher:
            def __init__(self, lines):
                self.lines = lines
            def send(self, command):
                pass
            def until(self, prefix, timeout):
                return self.lines
            analyze = leaf.Teacher.analyze
            go = leaf.Teacher.go
        for lines in (["info depth 8 score cp -321 upperbound pv 5a4a", "bestmove 5a4a"],
                      ["info depth 8 score mate -3 pv 5a4a", "bestmove 5a4a"]):
            worker = self.worker()
            worker.teacher = Teacher(lines)
            self.assertEqual(worker.transform(dict(sfen=ROOT_SFEN, source_game='g'))['skip'], 'missing_exact_teacher_cp')

    def test_own_search_path_replay_and_lineage(self):
        worker = self.worker()
        args = worker.args
        args.sample_leaves, args.sample_nodes = 2, 3000
        root = dict(sfen=ROOT_SFEN, source_game='original-game')
        class Engine:
            def __init__(self, moves):
                self.moves = moves
            def send(self, command):
                pass
            def until(self, prefix, timeout):
                return [prefix + json.dumps(dict(nodes=3000, positions=[dict(
                    sfen=LEAF_SFEN, score_cp=-100, ply=1, moves=self.moves)]))]
        with sqlite3.connect(':memory:') as db:
            rows = list(leaf.own_search_roots([root], args, Engine(['5e5d']), worker.referee, db))
            self.assertEqual(rows[0]['source_game'], 'original-game')
            self.assertEqual(rows[0]['position_command'], 'position sfen ' + ROOT_SFEN + ' moves 5e5d')
            self.assertTrue(rows[0]['root_source']['history_preserved'])
            with patch.object(Engine, 'send', side_effect=AssertionError('must resume cached samples')):
                self.assertEqual(list(leaf.own_search_roots([root], args, Engine([]), worker.referee, db)), rows)
        with sqlite3.connect(':memory:') as db:
            with self.assertRaisesRegex(ValueError, 'root-to-sample path contains an illegal move'):
                list(leaf.own_search_roots([root], args, Engine(['7g7f']), worker.referee, db))

    def test_match_root_and_pv_extraction_survives_shared_referee_use(self):
        class Referee:
            def __init__(self):
                self.at_root = True
            def state(self, command):
                if command.startswith('position '):
                    self.at_root = True
                    return dict(sfen=ROOT_SFEN, side='b', outcome='none', legal={'5e5d'})
                if command == 'move 5e5d' and self.at_root:
                    self.at_root = False
                    return dict(sfen=LEAF_SFEN, side='w', outcome='none', legal={'5a4a'})
                raise ValueError('PV replay did not reset to the root')
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp); (directory / 'games').mkdir()
            (directory / 'manifest.json').write_text(json.dumps(dict(openings_sha256='suite-hash')))
            (directory / 'games/game.json').write_text(json.dumps(dict(
                id='game-b', opening_id='opening-1', moves=['5e5d'],
                events=[dict(applied=True, engine='candidate', ply=1, move='5e5d', score=dict(pv=['5e5d']))])))
            referee = Referee()
            roots = leaf.match_roots([directory], referee, 'both', 'candidate')
            original = next(roots)
            referee.state('move 5e5d')  # Sample consumer can leave the shared referee elsewhere.
            pv = next(roots)
            self.assertEqual(pv['source_game'], original['source_game'])
            self.assertEqual(pv['source_game'], 'match-opening:suite-hash:opening-1')
            self.assertEqual(pv['sfen'], LEAF_SFEN)
            with self.assertRaises(StopIteration):
                next(roots)

    def test_resume_cache_and_completed_data_checksum(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / 'roots.jsonl'
            source.write_text(''.join(json.dumps(dict(sfen=f'4k4/9/9/9/9/9/9/9/4K4 b {i}P 1',
                                                       source_game=f'game-{i}')) + '\n' for i in range(1, 7)))
            args = self.args(directory / 'output')
            args.data, args.workers = [source], 1
            calls = []
            class Worker:
                engine = teacher = argparse.Namespace(identity=['id name fixture'])
                def __init__(self, args):
                    pass
                def close(self):
                    pass
                def transform(self, row):
                    calls.append(row['source_game'])
                    if row['source_game'] == 'game-5':
                        raise RuntimeError('interrupted')
                    return dict(row=dict(row, score_cp=100, qsearch_pv=[], teacher_depth=5))
            with patch.object(leaf, 'LeafWorker', Worker):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    leaf.run(args)
            with closing(sqlite3.connect(args.output / 'work.sqlite')) as db, db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM work').fetchone()[0], 4)
            calls.clear()
            Worker.transform = lambda self, row: (calls.append(row['source_game']) or
                                                  dict(row=dict(row, score_cp=100, qsearch_pv=[], teacher_depth=5)))
            with patch.object(leaf, 'LeafWorker', Worker):
                result = leaf.run(args)
            self.assertEqual(result['positions'], 6)
            self.assertEqual(calls, ['game-5', 'game-6'])
            with patch.object(leaf, 'LeafWorker', side_effect=AssertionError('must use completed data')):
                self.assertEqual(leaf.run(args), result)
            with (args.output / 'data.jsonl').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                leaf.run(args)

    def test_excludes_original_games_and_final_leaf_positions(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source, exclude = directory / 'roots.jsonl', directory / 'test-only.jsonl'
            rows = [dict(sfen=ROOT_SFEN, source_game='excluded-game'),
                    dict(sfen=ROOT_SFEN, source_game='different-game'),
                    dict(sfen='4k4/9/9/9/9/9/9/9/4K4 b 2P 1', source_game='keep')]
            source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            exclude.write_text(json.dumps(dict(sfen=LEAF_SFEN, source_game='excluded-game')) + '\n')
            args = self.args(directory / 'output'); args.data, args.exclude = [source], [exclude]
            class Worker:
                engine = teacher = argparse.Namespace(identity=['id name fixture'])
                def __init__(self, args):
                    pass
                def close(self):
                    pass
                def transform(self, row):
                    return dict(row=dict(row, sfen=row['sfen'] if row['source_game'] == 'keep' else LEAF_SFEN,
                                         score_cp=100, qsearch_pv=[], teacher_depth=5))
            with patch.object(leaf, 'LeafWorker', Worker):
                report = leaf.run(args)
            self.assertEqual(report['positions'], 1)
            self.assertEqual(report['statistics']['root_excluded_game'], 1)
            self.assertEqual(report['statistics']['leaf_excluded_position_or_mirror'], 1)

    def test_actual_engine_leaf_generation(self):
        if SKIP_ENGINE:
            self.skipTest('Real diagnostic integration disabled explicitly')
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / 'roots.jsonl'
            source.write_text(json.dumps(dict(sfen=ROOT_SFEN, source_game='real-game')) + '\n')
            args = self.args(directory / 'output')
            args.data, args.nodes, args.min_depth, args.workers = [source], 1000, 1, 1
            result = leaf.run(args)
            self.assertEqual(result['positions'], 1)
            row = json.loads((args.output / 'data.jsonl').read_text())
            self.assertEqual(row['source_game'], 'real-game')
            self.assertEqual(row['perspective'], 'black')
            self.assertTrue(row['qsearch_pv'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=ENGINE)
    parser.add_argument('--referee', type=Path, default=REFEREE)
    parser.add_argument('--skip-engine', action='store_true')
    args, rest = parser.parse_known_args()
    ENGINE, REFEREE, SKIP_ENGINE = args.engine, args.referee, args.skip_engine
    unittest.main(argv=[sys.argv[0]] + rest)
