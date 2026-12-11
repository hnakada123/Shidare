#!/usr/bin/env python3
"""Self-search opening book generation, Minimax backup, injection, and release tests."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

from tool_imports import ROOT, TEXT
import package_release as package
import validate_generated_book as validator
from shidare_tools.book import read_book
from shidare_tools.book_gen import (
    build_rights_documents,
    compute_minimax,
    find_holes,
    pv_line,
    select_frontier,
)
from shidare_tools.files import digest_file
from shidare_tools.usi import START_KEY

ENGINE = ROOT / 'build/shidare'
REFEREE = ROOT / 'build/shidare_match_referee'


def make_node(key_name, ply, side, eval_score=None, eval_depth=5, eval_nodes=1000,
              outcome='none', pinned=False, in_black=True, in_white=True):
    return {
        'key': key_name, 'sfen': f'{key_name} {ply + 1}', 'history': [],
        'ply': ply, 'side': side, 'in_black': in_black, 'in_white': in_white,
        'pinned': pinned, 'outcome': outcome,
        'eval_score': eval_score, 'eval_depth': eval_depth, 'eval_nodes': eval_nodes,
        'eval_multipv': 1, 'eval_pv': [],
        'minimax_black': None, 'minimax_white': None,
        'minimax_depth_black': 0, 'minimax_depth_white': 0,
    }


def make_edge(parent, move, child, score=0, depth=5, nodes=1000, eb=True, ew=True):
    return {
        'parent_key': parent, 'move': move, 'child_key': child,
        'score': score, 'depth': depth, 'nodes': nodes, 'pv': [move],
        'expanded_black': eb, 'expanded_white': ew, 'injected': False,
    }


class MinimaxUnitTests(unittest.TestCase):
    def test_minimax_asymmetric_dag_and_cycle_exclusion(self):
        # Root (b, ply 0) -> m1 -> A (w, ply 1) -> r1 -> L1 (b, +40)
        #                                       -> r2 -> L2 (b, -80)  => A = min(40, -80) = -80
        #                 -> m2 -> B (w, ply 1) -> r3 -> L1 (b, +40)  (DAG transposition merge)
        #                                       -> r4 -> Root (cycle back-edge, must be ignored)
        # So Black Root chooses m2 (+40) over m1 (-80).
        nodes = {
            START_KEY: make_node(START_KEY, 0, 'b', eval_score=10),
            'A': make_node('A', 1, 'w', eval_score=-10),
            'B': make_node('B', 1, 'w', eval_score=-5),
            'L1': make_node('L1', 2, 'b', eval_score=40, eval_depth=8),
            'L2': make_node('L2', 2, 'b', eval_score=-80, eval_depth=8),
        }
        edges = {
            START_KEY: [make_edge(START_KEY, '2g2f', 'A', score=15),
                        make_edge(START_KEY, '7g7f', 'B', score=10)],
            'A': [make_edge('A', '8c8d', 'L1', score=-40),
                  make_edge('A', '3c3d', 'L2', score=80)],
            'B': [make_edge('B', '8c8d', 'L1', score=-40),
                  make_edge('B', '5a5b', START_KEY, score=0)],
        }
        res_b = compute_minimax(nodes, edges, 'b')
        self.assertEqual(res_b['values']['A'], -80)
        self.assertEqual(res_b['values']['B'], 40)
        self.assertEqual(res_b['values'][START_KEY], 40)
        self.assertEqual(res_b['best_edge'][START_KEY]['move'], '7g7f')
        self.assertIn(('B', '5a5b'), res_b['cycle_edges'])
        self.assertEqual(pv_line(res_b), ['7g7f', '8c8d'])

        # Same graph from White's perspective (Root is OPP so White minimizes White's score):
        # L1 is +40 for Black => -40 for White. L2 is -80 for Black => +80 for White.
        # A (White turn) maximizes White => +80 via 3c3d.
        # B (White turn) maximizes White => -40 via 8c8d (cycle edge excluded).
        # Root (Black/OPP turn) minimizes White => min(+80, -40) = -40 via 7g7f.
        res_w = compute_minimax(nodes, edges, 'w')
        self.assertEqual(res_w['values']['A'], 80)
        self.assertEqual(res_w['values']['B'], -40)
        self.assertEqual(res_w['values'][START_KEY], -40)
        self.assertEqual(res_w['best_edge'][START_KEY]['move'], '7g7f')

    def test_find_holes_detects_better_unexpanded_sibling_and_floor(self):
        nodes = {
            START_KEY: make_node(START_KEY, 0, 'b', eval_score=20),
            'A': make_node('A', 1, 'w', eval_score=90),  # -90 for Black
        }
        edges = {
            START_KEY: [
                make_edge(START_KEY, '2g2f', 'A', score=25, eb=True, ew=False),
                make_edge(START_KEY, '7g7f', 'UNEXP', score=15, eb=False, ew=False),
            ]
        }
        mm = {'b': compute_minimax(nodes, edges, 'b')}
        holes = find_holes(nodes, edges, ['b'], mm, black_floor=0, white_floor=-120)
        self.assertEqual(len(holes), 1)
        self.assertEqual(holes[0]['key'], START_KEY)
        self.assertEqual(holes[0]['best_alt'], '7g7f')
        self.assertEqual(holes[0]['minimax'], -90)

    def test_select_frontier_prunes_opponent_blunder_and_prioritizes_pinned(self):
        nodes = {
            START_KEY: make_node(START_KEY, 0, 'b', eval_score=10),
            'PRUNED': make_node('PRUNED', 1, 'w', eval_score=-300, eval_nodes=1000),  # +300 for Black
            'PINNED': make_node('PINNED', 1, 'w', eval_score=-300, eval_nodes=1000, pinned=True),
            'NORMAL': make_node('NORMAL', 1, 'w', eval_score=0, eval_nodes=0),
        }
        edges = {
            START_KEY: [
                make_edge(START_KEY, '2g2f', 'PRUNED', score=300, eb=True, ew=False),
                make_edge(START_KEY, '7g7f', 'PINNED', score=300, eb=True, ew=False),
                make_edge(START_KEY, '5g5f', 'NORMAL', score=0, eb=True, ew=False),
            ]
        }
        mm = {'b': compute_minimax(nodes, edges, 'b')}
        frontier = select_frontier(nodes, edges, ['b'], mm, max_ply=10,
                                   prune_advantage=250, batch_size=10)
        keys = [u for u, _, _ in frontier]
        self.assertNotIn('PRUNED', keys)
        self.assertEqual(keys[0], 'PINNED')
        self.assertIn('NORMAL', keys)

    def test_external_engine_rights_stay_unconfirmed(self):
        report = {
            'engine_identity': ['id name ExternalEngine 1.0'],
            'engine_sha256': 'a' * 64,
            'eval_file': 'ext.bin',
            'eval_sha256': 'b' * 64,
            'book_sha256': 'c' * 64,
        }
        notice, rights = build_rights_documents(report, Path('book.db'))
        self.assertIn('要ライセンス確認', notice)
        self.assertEqual(rights['status'], 'unconfirmed')
        self.assertFalse(rights['release_book_ready'])


class SelfSearchEndToEndTests(unittest.TestCase):
    def test_full_pipeline_init_expand_inject_deepen_export_validate_release(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work_db = root / 'self_book.sqlite'
            book_path = root / 'shidare_book.db'
            cmd = [sys.executable, '-B', str(ROOT / 'tools/generate_book.py')]

            # 1. init
            subprocess.run(
                cmd + ['init', '--work-db', str(work_db), '--engine', str(ENGINE),
                       '--referee', str(REFEREE), '--sides', 'both', '--max-ply', '6',
                       '--first-moves', '2g2f', '--opp-first-moves', '2g2f', '7g7f'],
                check=True, capture_output=True, **TEXT
            )

            # 2. expand (small fast budget using built-in HCE for unit test speed)
            subprocess.run(
                cmd + ['expand', '--work-db', str(work_db), '--referee', str(REFEREE),
                       '--budget-searches', '6', '--our-nodes', '3000', '--opp-nodes', '2000',
                       '--our-multipv', '2', '--opp-multipv', '2', '--opp-branching', '2',
                       '--workers', '2', '--hash', '16'],
                check=True, capture_output=True, **TEXT
            )

            # 3. inject an opening sequence from a match test file (both JSON and plain USI)
            inj_json = root / 'match.json'
            inj_json.write_text(json.dumps({'games': [{'moves': ['7g7f', '3c3d', '2g2f', '8c8d']}]}))
            inj_txt = root / 'lines.txt'
            inj_txt.write_text('# sample line\n2g2f 3c3d 2f2e 2b3c\n')
            inj_out = subprocess.run(
                cmd + ['inject', '--work-db', str(work_db), '--referee', str(REFEREE),
                       '--input', str(inj_json), str(inj_txt)],
                check=True, capture_output=True, **TEXT
            )
            self.assertEqual(json.loads(inj_out.stdout)['sequences'], 2)

            # 4. expand pinned injected nodes + deepen
            subprocess.run(
                cmd + ['expand', '--work-db', str(work_db), '--referee', str(REFEREE),
                       '--budget-searches', '6', '--our-nodes', '3000', '--opp-nodes', '2000',
                       '--our-multipv', '2', '--opp-multipv', '2', '--opp-branching', '2',
                       '--workers', '2', '--hash', '16'],
                check=True, capture_output=True, **TEXT
            )
            subprocess.run(
                cmd + ['deepen', '--work-db', str(work_db), '--referee', str(REFEREE),
                       '--nodes', '5000', '--multipv', '2', '--max-targets', '2',
                       '--workers', '1', '--threads', '1', '--hash', '16'],
                check=True, capture_output=True, **TEXT
            )

            # 5. status
            status = json.loads(subprocess.run(
                cmd + ['status', '--work-db', str(work_db)],
                check=True, capture_output=True, **TEXT
            ).stdout)
            self.assertGreater(status['evaluated_nodes'], 0)
            self.assertIsNotNone(status['root_minimax']['b'])
            self.assertIsNotNone(status['root_minimax']['w'])

            # 6. export with rights documents
            exp = json.loads(subprocess.run(
                cmd + ['export', '--work-db', str(work_db), '--referee', str(REFEREE),
                       '--output', str(book_path), '--max-candidates', '2', '--write-rights'],
                check=True, capture_output=True, **TEXT
            ).stdout)
            self.assertGreater(exp['positions'], 0)
            parsed = read_book(book_path)
            self.assertEqual(parsed.max_ply, 6)
            self.assertIn(START_KEY, parsed.entries)
            # Black first move was restricted to 2g2f.
            self.assertEqual(parsed.entries[START_KEY][0][0], '2g2f')

            # 7. validate_generated_book must pass on self-search output
            val_args = SimpleNamespace(book=book_path, referee=REFEREE, workers=2)
            with contextlib.redirect_stdout(io.StringIO()):
                val = validator.run(val_args)
            self.assertTrue(val['success'])
            self.assertEqual(val['source_type'], 'self-search')

            # 8. package_release --purpose release must accept confirmed self-search book
            pkg_zip = root / 'release_with_book.zip'
            pkg_args = SimpleNamespace(
                engine=ENGINE, book=book_path,
                redistribution=root / 'redistribution.json',
                notice=root / 'NOTICE.txt',
                purpose='release', output=pkg_zip,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                pkg_report = package.build_package(pkg_args)
            self.assertTrue(pkg_report['book_included'])
            self.assertTrue(pkg_report['book_redistribution_confirmed'])

            # 9. Extracted release binary loads and plays the generated book from an unrelated cwd
            extracted = root / 'dist'
            with zipfile.ZipFile(pkg_zip) as zf:
                zf.extractall(extracted)
                for info in zf.infolist():
                    p = extracted / info.filename
                    p.chmod((info.external_attr >> 16) & 0o777)
            bundled = next(extracted.rglob('shidare.exe' if os.name == 'nt' else 'shidare'))
            unrelated = root / 'cwd'
            unrelated.mkdir()
            run_out = subprocess.run(
                [str(bundled)], input='usi\nisready\nposition startpos\ngo nodes 50\nquit\n',
                **TEXT, capture_output=True, check=True, cwd=unrelated
            )
            self.assertIn('book loaded ', run_out.stdout)
            self.assertIn('bestmove 2g2f', run_out.stdout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=ENGINE)
    parser.add_argument('--referee', type=Path, default=REFEREE)
    options, remaining = parser.parse_known_args()
    ENGINE, REFEREE = options.engine.resolve(), options.referee.resolve()
    unittest.main(argv=[sys.argv[0]] + remaining)
