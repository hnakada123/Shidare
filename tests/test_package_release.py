#!/usr/bin/env python3
"""同梱条件、ZIPの再現性、別ディレクトリからの既定定跡読込を検証する。"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

from tool_imports import ROOT, TEXT
import package_release as package
from shidare_tools.files import digest_file
from shidare_tools.usi import START_KEY


class PackageTests(unittest.TestCase):
    def test_preview_layout_and_unconfirmed_release_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            book = root / 'input.db'
            book.write_text(f'#YANEURAOU-DB2016 1.00\nsfen {START_KEY} 1\n7g7f none 0 0 1\n')
            book.with_suffix('.json').write_text(json.dumps({'book_sha256': digest_file(book),
                                                            'source_archive_sha256': 'fixture'}))
            rights = root / 'rights.json'
            rights.write_text(json.dumps({'status': 'unconfirmed', 'source_archive_sha256': 'fixture'}))
            notice = root / 'NOTICE.txt'
            notice.write_text('fixture notice\n', encoding='utf-8')
            args = SimpleNamespace(engine=ENGINE, book=book, redistribution=rights, notice=notice,
                                   purpose='release', output=root / 'package.zip')
            with self.assertRaisesRegex(ValueError, 'redistribution is unconfirmed'):
                package.build_package(args)
            self.assertFalse(args.output.exists())
            args.purpose = 'preview'
            with contextlib.redirect_stdout(io.StringIO()): package.build_package(args)
            original = digest_file(args.output)
            with contextlib.redirect_stdout(io.StringIO()): package.build_package(args)
            self.assertEqual(original, digest_file(args.output))
            extracted = root / '展開 先'
            with zipfile.ZipFile(args.output) as archive:
                archive.extractall(extracted)
                for info in archive.infolist():
                    path = extracted / info.filename
                    path.chmod((info.external_attr >> 16) & 0o777)
                    if path.name == 'manifest.json': manifest = json.loads(path.read_text())
                engine = next(extracted.rglob('shidare.exe' if os.name == 'nt' else 'shidare'))
                for name, sha in manifest['files'].items():
                    self.assertEqual(digest_file(engine.parent / name), sha)
            outside = root / 'unrelated cwd'
            outside.mkdir()
            result = subprocess.run([str(engine)], input='usi\nisready\nposition startpos\ngo nodes 50\nquit\n',
                                    **TEXT, capture_output=True, check=True, cwd=outside)
            self.assertIn('book loaded ', result.stdout)
            self.assertIn('bestmove 7g7f', result.stdout)
            self.assertFalse(manifest['book_redistribution_confirmed'])
            self.assertTrue(manifest['book_included'])

    def test_book_hash_and_permission_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            book = root / 'book.db'
            book.write_text('fixture')
            book.with_suffix('.json').write_text(json.dumps({'book_sha256': 'incorrect', 'source_archive_sha256': 'a'}))
            rights = root / 'rights.json'
            rights.write_text(json.dumps({'status': 'confirmed', 'source_archive_sha256': 'b'}))
            args = SimpleNamespace(engine=ENGINE, book=book, redistribution=rights,
                                   purpose='preview', output=root / 'book.zip')
            with self.assertRaisesRegex(ValueError, 'Book differs'): package.build_package(args)
            book.with_suffix('.json').write_text(json.dumps({'book_sha256': digest_file(book), 'source_archive_sha256': 'a'}))
            with self.assertRaisesRegex(ValueError, 'different source archive'): package.build_package(args)

    def test_self_search_book_release_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            book = root / 'self.db'
            book.write_text(f'#YANEURAOU-DB2016 1.00\nsfen {START_KEY} 1\n2g2f none 10 5 1\n')
            book_sha = digest_file(book)
            book.with_suffix('.json').write_text(json.dumps({
                'source_type': 'self-search', 'book_sha256': book_sha,
                'engine_sha256': 'e' * 64, 'eval_sha256': 'v' * 64,
            }))
            notice = root / 'NOTICE.txt'
            notice.write_text('self-search notice\n', encoding='utf-8')
            rights = root / 'rights.json'
            args = SimpleNamespace(engine=ENGINE, book=book, redistribution=rights, notice=notice,
                                   purpose='release', output=root / 'self.zip')
            rights.write_text(json.dumps({
                'source_type': 'self-search', 'status': 'confirmed', 'release_book_ready': True,
                'book_sha256': 'wrong', 'engine_sha256': 'e' * 64, 'eval_sha256': 'v' * 64,
                'permission_evidence_url': 'LICENSE', 'permission_text': 'GPL-3.0',
            }))
            with self.assertRaisesRegex(ValueError, 'different self-search book'):
                package.build_package(args)
            rights.write_text(json.dumps({
                'source_type': 'self-search', 'status': 'confirmed', 'release_book_ready': True,
                'book_sha256': book_sha, 'engine_sha256': 'e' * 64, 'eval_sha256': 'other',
                'permission_evidence_url': 'LICENSE', 'permission_text': 'GPL-3.0',
            }))
            with self.assertRaisesRegex(ValueError, 'different generator engine or eval'):
                package.build_package(args)
            rights.write_text(json.dumps({
                'source_type': 'self-search', 'status': 'confirmed', 'release_book_ready': True,
                'book_sha256': book_sha, 'engine_sha256': 'e' * 64, 'eval_sha256': 'v' * 64,
                'permission_evidence_url': 'LICENSE', 'permission_text': 'GPL-3.0',
            }))
            with contextlib.redirect_stdout(io.StringIO()):
                report = package.build_package(args)
            self.assertTrue(report['book_included'])
            self.assertTrue(report['book_redistribution_confirmed'])

    def test_engine_only_release(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'engine.zip'
            args = SimpleNamespace(engine=ENGINE, book=None, redistribution=None, purpose='release', output=path)
            with contextlib.redirect_stdout(io.StringIO()): report = package.build_package(args)
            self.assertFalse(report['book_included'])
            self.assertFalse(report['eval_included'])
            with zipfile.ZipFile(path) as archive:
                self.assertFalse(any('/book/' in name for name in archive.namelist()))
                self.assertFalse(any('/eval/' in name for name in archive.namelist()))
                # README 冒頭の <picture> が参照するバナーが、README と同じ位置関係で入っている。
                names = {name.split('/', 1)[1] for name in archive.namelist()}
                for banner in ('assets/banner/shidare-banner.svg', 'assets/banner/shidare-banner-dark.svg'):
                    self.assertIn(banner, names)
                    self.assertIn(banner, report['files'])

    def test_reject_crlf_text_from_repository(self):
        # Windows の core.autocrlf で CRLF になった README などを入れると、ZIP の中身がタグのファイルと一致しない。
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'assets' / 'banner').mkdir(parents=True)
            (root / 'README.md').write_bytes(b'# Shidare\r\n')
            (root / 'LICENSE').write_bytes(b'GPL\n')
            (root / 'assets' / 'banner' / 'b.svg').write_bytes(b'<svg/>\r\n')
            (root / 'assets' / 'banner' / 'b.png').write_bytes(b'\x89PNG\r\n\x1a\n')  # バイナリの CR LF は対象外
            args = SimpleNamespace(engine=ENGINE, book=None, redistribution=None, purpose='release',
                                   output=root / 'out' / 'engine.zip')
            with mock.patch.object(package, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, r'CRLF line endings in README\.md, assets/banner/b\.svg,'):
                    package.build_package(args)
                self.assertFalse(args.output.exists())
                (root / 'README.md').write_bytes(b'# Shidare\n')
                (root / 'assets' / 'banner' / 'b.svg').write_bytes(b'<svg/>\n')
                with contextlib.redirect_stdout(io.StringIO()): package.build_package(args)
            with zipfile.ZipFile(args.output) as archive:
                names = {name.split('/', 1)[1] for name in archive.namelist()}
            self.assertLessEqual({'README.md', 'LICENSE', 'assets/banner/b.svg', 'assets/banner/b.png'}, names)

    def test_engine_target_from_header(self):
        # ZIP の名前と USAGE.txt の OS・CPU は、ZIP を作るマシンではなく実行ファイルのヘッダーから決める。
        elf = lambda osabi, machine: (b'\x7fELF' + bytes([2, 1, 1, osabi]) + bytes(8)
                                      + struct.pack('<HH', 2, machine))
        pe = lambda machine: b'MZ' + bytes(0x3A) + struct.pack('<I', 0x40) + b'PE\0\0' + struct.pack('<H', machine)
        fat = lambda *cpus: struct.pack('>II', 0xCAFEBABE, len(cpus)) + b''.join(
            struct.pack('>I', cpu) + bytes(16) for cpu in cpus)
        cases = [
            (elf(0, 0x3E), ('linux', 'x86_64')),
            (elf(3, 0xB7), ('linux', 'arm64')),
            (pe(0x8664), ('windows', 'x86_64')),
            (pe(0xAA64), ('windows', 'arm64')),
            (struct.pack('<II', 0xFEEDFACF, 0x0100000C), ('macos', 'arm64')),
            (fat(0x01000007, 0x0100000C), ('macos', 'universal')),
            (fat(0x0100000C), ('macos', 'arm64')),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'engine'
            for header, expected in cases:
                path.write_bytes(header)
                self.assertEqual(package.engine_target(path), expected, header[:8])
            for header, message in (
                    (elf(9, 0x3E), 'Unsupported ELF'),
                    (elf(0, 0x03), 'Unsupported CPU'),
                    (b'MZ' + bytes(0x3E), 'no PE header'),
                    (b'MZ' + bytes(0x3A) + struct.pack('<I', 0xFFFFFFFC), 'no PE header'),
                    (b'\xcf\xfa\xed\xfe\x00', 'Truncated Mach-O'),
                    (struct.pack('>II', 0xCAFEBABE, 0xFFFFFFFF), 'Unsupported CPU in universal Mach-O'),
                    (struct.pack('>II', 0xCAFEBABE, 2), 'Unsupported CPU in universal Mach-O'),
                    (b'#!/bin/sh\n', 'Unknown executable')):
                path.write_bytes(header)
                with self.assertRaisesRegex(ValueError, message): package.engine_target(path)
        self.assertIn(package.engine_target(ENGINE)[0], package.SYSTEM_NAMES)

    def test_arch_from_engine_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build = root / 'build'
            build.mkdir()
            engine = build / ENGINE.name
            shutil.copy2(ENGINE, engine)
            cache = build / 'CMakeCache.txt'
            cache.write_text('SHIDARE_ARCH:STRING=avx2\n')
            args = SimpleNamespace(engine=engine, book=None, redistribution=None, purpose='release',
                                   output=root / 'engine.zip')
            with contextlib.redirect_stdout(io.StringIO()): report = package.build_package(args)
            self.assertEqual(report['arch'], 'avx2')
            with zipfile.ZipFile(args.output) as archive:
                # avx2版とportable版を同じ場所に展開しても混ざらないよう、フォルダー名に種別が入る。
                tops = {name.split('/', 1)[0] for name in archive.namelist()}
                self.assertEqual(len(tops), 1, tops)
                top = tops.pop()
                self.assertTrue(top.endswith('-avx2'), top)
                self.assertIn('AVX2版です。', archive.read(f'{top}/USAGE.txt').decode('utf-8'))
                self.assertEqual(json.loads(archive.read(f'{top}/manifest.json'))['arch'], 'avx2')
            args.arch = 'portable'
            with self.assertRaisesRegex(ValueError, 'SHIDARE_ARCH=avx2'): package.build_package(args)
            del args.arch
            cache.write_text('SHIDARE_ARCH:STRING=native\n')
            with self.assertRaisesRegex(ValueError, 'native'): package.build_package(args)
            # Windows PowerShell 5.1 は -DSHIDARE_ARCH=$arch の変数を展開せず、そのまま CMake に渡す。
            cache.write_text('SHIDARE_ARCH:STRING=$arch\n')
            with self.assertRaisesRegex(ValueError, r'Unknown SHIDARE_ARCH=\$arch'): package.build_package(args)
            cache.unlink()
            with self.assertRaisesRegex(ValueError, '--arch'): package.build_package(args)
            # 配置確認用なら種別が分からなくても作れる（フォルダー名に種別は入らない）。
            args.purpose = 'preview'
            with contextlib.redirect_stdout(io.StringIO()): report = package.build_package(args)
            self.assertIsNone(report['arch'])
            with zipfile.ZipFile(args.output) as archive:
                top = archive.namelist()[0].split('/', 1)[0]
                self.assertTrue(top.endswith('-preview'), top)
                self.assertNotIn('avx2', top)

    def test_bundled_nnue_autoload_from_unrelated_cwd(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest('numpy is not installed (needed to write the sample NNUE file)')
        from shidare_tools.nnue import format as nnue_v3
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nnue = root / 'sample.nnue'
            rng = np.random.default_rng(7)
            l1, l2, activation = 64, 32, 'pairwise'
            fc1_in = nnue_v3.fc1_inputs(l1, activation)
            weights = dict(
                ft_bias=rng.uniform(0.05, 0.45, l1),
                ft_weights=rng.normal(0.0, 0.03, (nnue_v3.FEATURES, l1)),
                psqt=rng.normal(0.0, 0.02, (nnue_v3.FEATURES, nnue_v3.BUCKETS)),
                fc1_w=rng.normal(0.0, 0.25, (nnue_v3.BUCKETS, l2, fc1_in)),
                fc1_b=rng.normal(0.0, 0.05, (nnue_v3.BUCKETS, l2)),
                fc2_w=rng.normal(0.0, 0.3, (nnue_v3.BUCKETS, nnue_v3.L3, l2)),
                fc2_b=rng.normal(0.0, 0.05, (nnue_v3.BUCKETS, nnue_v3.L3)),
                fc3_w=rng.normal(0.0, 0.05, (nnue_v3.BUCKETS, nnue_v3.L3)),
                fc3_b=rng.normal(0.0, 0.05, nnue_v3.BUCKETS),
            )
            net, _, _ = nnue_v3.quantize(weights, activation)
            nnue_v3.write(nnue, net)
            pkg = root / 'with_nnue.zip'
            args = SimpleNamespace(engine=ENGINE, eval_file=nnue, book=None, redistribution=None,
                                   purpose='release', output=pkg)
            with contextlib.redirect_stdout(io.StringIO()): report = package.build_package(args)
            self.assertTrue(report['eval_included'])
            extracted = root / 'dist dir'
            with zipfile.ZipFile(pkg) as archive:
                archive.extractall(extracted)
                for info in archive.infolist():
                    path = extracted / info.filename
                    path.chmod((info.external_attr >> 16) & 0o777)
            engine = next(extracted.rglob('shidare.exe' if os.name == 'nt' else 'shidare'))
            outside = root / 'other cwd'
            outside.mkdir()
            # 1) Auto-load on isready without explicit setoption
            res1 = subprocess.run([str(engine)], input='usi\nisready\nposition startpos\ngo nodes 50\nquit\n',
                                  **TEXT, capture_output=True, check=True, cwd=outside)
            self.assertIn('option name EvalFile type string default eval/shidare.nnue', res1.stdout)
            self.assertIn('info string evaluation NNUE', res1.stdout)
            self.assertRegex(res1.stdout, r'info string NNUE kernel (avx2|generic)\b')
            # 2) Explicit relative setoption (as sent by GUIs echoing defaults) and explicit reset to <empty>
            #    Even if the unrelated CWD contains an attacker-controlled ./eval/shidare.nnue, the bundled
            #    NNUE next to the executable must take precedence over CWD.
            decoy_eval = outside / 'eval' / 'shidare.nnue'
            decoy_eval.parent.mkdir(parents=True)
            decoy_eval.write_bytes(b'corrupted decoy nnue')
            res2 = subprocess.run([str(engine)],
                                  input='usi\nsetoption name EvalFile value eval/shidare.nnue\nisready\n'
                                        'setoption name EvalFile value <empty>\nisready\nquit\n',
                                  **TEXT, capture_output=True, check=True, cwd=outside)
            self.assertNotIn('EvalFile load failed', res2.stdout)
            self.assertIn('info string evaluation NNUE', res2.stdout)
            self.assertIn('info string evaluation handcrafted', res2.stdout)
            # 3) 手順に反して探索中に最初の isready が届いても、探索を止めて bestmove を返してから
            #    NNUE に差し替える（探索スレッドが使う評価関数・置換表を探索中に入れ替えない）。
            res3 = subprocess.run([str(engine)], input='usi\nposition startpos\ngo infinite\nisready\nquit\n',
                                  **TEXT, capture_output=True, check=True, cwd=outside, timeout=60)
            lines = res3.stdout.splitlines()
            bestmoves = [i for i, line in enumerate(lines) if line.startswith('bestmove ')]
            self.assertEqual(len(bestmoves), 1, res3.stdout)
            self.assertLess(bestmoves[0], lines.index('readyok'))
            self.assertIn('info string evaluation NNUE', res3.stdout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=ROOT / 'build/shidare')
    args, remaining = parser.parse_known_args()
    ENGINE = args.engine.resolve()
    unittest.main(argv=[sys.argv[0]] + remaining)
