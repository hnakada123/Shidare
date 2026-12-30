#!/usr/bin/env python3
"""NNUE v3/v4 export, datagen/.sdata loader, and Python/C++ integer inference interoperability."""
import argparse
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

from tool_imports import TEXT  # tools/ も import 経路に入る
try:
    import numpy as np
except ImportError:
    np = None

from shidare_tools.usi import LineProcess
from shidare_tools.engines import Referee, Teacher
from shidare_tools.sfen import HAND_LIMITS, parse_sfen
if np is not None:
    from shidare_tools import sdata
    from shidare_tools.nnue import format as nnue_v3


ENGINE = None


@unittest.skipIf(np is None, 'NumPy is required for NNUE/sdata tests')
class TrainingTests(unittest.TestCase):
    def test_teacher_does_not_reuse_shallow_cp_after_mate(self):
        class FakeTeacher:
            send = lambda self, command: None
            go = Teacher.go

            def until(self, prefix, timeout):
                return ['info depth 1 score cp 200 pv 5e5d',
                        'info depth 2 score mate 3 pv 5e5d', 'bestmove 5e5d']
        move, score = Teacher.analyze(FakeTeacher(), 'position startpos', 'go nodes 1000', 10)
        self.assertEqual(move, '5e5d')
        self.assertIsNone(score)

    def test_shidare_datagen_and_sdata_loader(self):
        import subprocess
        datagen = ENGINE.resolve().parent / 'shidare_datagen'
        sdata_so = ENGINE.resolve().parent / 'libshidare_sdata.so'
        if not datagen.exists() or not sdata_so.exists():
            self.skipTest('shidare_datagen or libshidare_sdata.so not built')
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'sample.sdata'
            subprocess.run([
                str(datagen), '--output', str(out), '--positions', '64',
                '--threads', '2', '--nodes', '400', '--depth', '6', '--seed', '123',
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.assertEqual(out.stat().st_size, 64 * 112)
            early = Path(temp) / 'early.sdata'
            filtered = subprocess.run([
                str(datagen), '--output', str(early), '--positions', '64',
                '--threads', '1', '--nodes', '400', '--depth', '6', '--seed', '123',
                '--endgame-record-prob', '0', '--max-qsearch-gap', '600',
            ], check=True, capture_output=True, **TEXT, timeout=60)
            counts = list(map(int, filtered.stderr.split('bucket (0..7):')[1].split()))
            self.assertEqual(sum(counts), 64)
            self.assertEqual(counts[6:], [0, 0])
            self.assertEqual(early.stat().st_size, 64 * 112)

            # Softmax MultiPV 中盤分岐モードの決定性と出力整合性を検証する。
            sm1 = Path(temp) / 'softmax1.sdata'
            sm2 = Path(temp) / 'softmax2.sdata'
            for dst in (sm1, sm2):
                sm_res = subprocess.run([
                    str(datagen), '--output', str(dst), '--positions', '48',
                    '--threads', '1', '--nodes', '500', '--depth', '5', '--seed', '777',
                    '--min-random-plies', '0', '--max-random-plies', '0', '--min-record-ply', '2',
                    '--softmax-prob', '0.8', '--softmax-max-ply', '30', '--softmax-multipv', '3',
                    '--softmax-temp', '50', '--softmax-margin', '200',
                ], check=True, capture_output=True, **TEXT, timeout=60)
                self.assertIn('softmax_branches=', sm_res.stderr)
                branches = int(sm_res.stderr.split('softmax_branches=')[1].split()[0])
                self.assertGreater(branches, 0)
            self.assertEqual(sm1.read_bytes(), sm2.read_bytes())
            lib = sdata.load_library(sdata_so)
            with sdata.SdataReader(lib, [out], 16, False, 20, 50, 1) as train, \
                    sdata.SdataReader(lib, [out], 16, True, 20, 0, 1) as validation:
                self.assertEqual(train.count + validation.count, 64)
                train.shuffle(3)
                batches = list(train.batches(prefetch=2))
                self.assertEqual(sum(len(batch[4]) for batch in batches), train.count)
                for stm_idx, stm_off, nstm_idx, nstm_off, buckets, scores, wdls in batches:
                    for idx, off in ((stm_idx, stm_off), (nstm_idx, nstm_off)):
                        self.assertEqual(off[0], 0)
                        self.assertTrue(np.all(np.diff(np.append(off, len(idx))) > 0))
                        self.assertTrue(np.all((idx >= 0) & (idx < nnue_v3.FEATURES)))
                    self.assertTrue(np.all((buckets >= 0) & (buckets < nnue_v3.BUCKETS)))
                    self.assertTrue(set(wdls.tolist()) <= {0.0, 0.5, 1.0})
                self.assertIsNone(train.next_batch())
                # 途中で打ち切っても先読みスレッドが終わる。
                train.reset()
                batches = train.batches(prefetch=1)
                self.assertEqual(len(next(batches)[4]), 16)
                batches.close()
                train.reset()
                self.assertIsNotNone(train.next_batch())

            # 途中で切れたファイルや別形式のファイルは、理由付きで開くこと自体を拒否する。
            truncated = Path(temp) / 'truncated.sdata'
            truncated.write_bytes(out.read_bytes()[:-1])
            other = Path(temp) / 'other.sdata'
            other.write_bytes(b'\xff' * 112)
            for bad, reason in ((truncated, 'multiple of 112'), (other, 'out-of-range')):
                with self.assertRaisesRegex(sdata.SdataError, reason):
                    sdata.SdataReader(lib, [out, bad], 16, False, 20, 0, 1)
            appended = subprocess.run([
                str(datagen), '--output', str(truncated), '--append', '--positions', '8',
                '--threads', '1', '--nodes', '200', '--depth', '4', '--seed', '5',
            ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, **TEXT)
            self.assertNotEqual(appended.returncode, 0)
            self.assertIn('not a multiple of 112', appended.stderr)

    def test_weighted_sampling_uses_only_training_games(self):
        import struct
        library = ENGINE.resolve().parent / 'libshidare_sdata.so'
        if not library.exists():
            self.skipTest('libshidare_sdata.so not built')
        lib = sdata.load_library(library)
        with tempfile.TemporaryDirectory() as temp:
            # Each source has 20 validation and 80 training games. The CP label identifies the row.
            paths = [Path(temp) / 'first.sdata', Path(temp) / 'second.sdata']
            for source, path in enumerate(paths):
                with path.open('wb') as out:
                    for game in range(100):
                        record = bytearray(112)
                        struct.pack_into('<HH', record, 0, (4 << 5) | 22, (76 << 5) | 8)
                        record[94:97] = bytes((76, 4, 2))  # king squares and on-board piece count
                        struct.pack_into('<hHQ', record, 100, 100 * source + game, 1, game)
                        out.write(record)

            def scores(reader):
                return np.concatenate([batch[5] for batch in reader.batches()]).tolist()

            with sdata.SdataReader(lib, paths, 13, True, 20, 0, 1) as validation:
                self.assertEqual(scores(validation), list(range(20)) + list(range(100, 120)))
            runs = []
            for _ in range(2):
                with sdata.SdataReader(lib, paths, 13, False, 20, 0, 1, weights=[.5, 1.25]) as train:
                    self.assertEqual(train.file_epoch_counts, [40, 100])
                    self.assertEqual(train.count, 140)
                    train.shuffle(7)
                    first = scores(train)
                    train.reset()
                    self.assertEqual(first, scores(train))
                    train.shuffle(8)
                    second = scores(train)
                    self.assertNotEqual(first, second)
                    for epoch in (first, second):
                        self.assertEqual(len(epoch), 140)
                        old = [x for x in epoch if x < 100]
                        self.assertEqual(len(old), len(set(old)))
                        self.assertEqual(len(old), 40)
                        self.assertTrue(set(old) <= set(range(20, 100)))
                        self.assertEqual({x for x in epoch if x >= 100}, set(range(120, 200)))
                    runs.append((first, second))
            self.assertEqual(*runs)

    def test_shidare_datagen_reports_a_dead_usi_teacher(self):
        import os
        import subprocess
        datagen = ENGINE.resolve().parent / 'shidare_datagen'
        if not datagen.exists() or os.name == 'nt':
            self.skipTest('shidare_datagen with --usi-teacher (POSIX) not built')
        with tempfile.TemporaryDirectory() as temp:
            # usi・isready には答え、最初の探索要求で終了する教師。
            teacher = Path(temp) / 'dying_teacher'
            teacher.write_text(f'#!{sys.executable}\n' + (
                'import sys\n'
                'for line in sys.stdin:\n'
                '    command = line.strip()\n'
                '    if command == "usi": print("id name dying\\nusiok", flush=True)\n'
                '    elif command == "isready": print("readyok", flush=True)\n'
                '    elif command.startswith("go"): sys.exit(0)\n'))
            teacher.chmod(0o755)
            out = Path(temp) / 'dead.sdata'
            result = subprocess.run([
                str(datagen), '--output', str(out), '--positions', '8', '--threads', '2',
                '--usi-teacher', str(teacher),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, **TEXT, timeout=60)
            # SIGPIPE で黙って終わらず（-13）、理由を示して失敗し、記録の途中で切れたファイルを残さない。
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn('USI teacher exited or stopped responding', result.stderr)
            self.assertIn('FAILED: 2 worker(s)', result.stderr)
            self.assertEqual(out.stat().st_size % 112, 0)

    def test_shidare_datagen_convert_skips_unusable_scores(self):
        import subprocess
        datagen = ENGINE.resolve().parent / 'shidare_datagen'
        if not datagen.exists():
            self.skipTest('shidare_datagen not built')
        sfen = 'lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1'
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'teacher.jsonl'
            # nan・inf・int を超える値は 0 cp などに化けさせず飛ばす。wdl の nan も同じ。
            source.write_text(''.join(f'{{"sfen": "{sfen}", "score_cp": {score}, "source_game": "g{i}"}}\n'
                                      for i, score in enumerate(('nan', 'inf', '-1e300', '4294967296', '120')))
                              + f'{{"sfen": "{sfen}", "score_cp": 10, "wdl": nan, "source_game": "g9"}}\n')
            out = Path(temp) / 'converted.sdata'
            result = subprocess.run([str(datagen), '--convert-jsonl', str(source), '--output', str(out)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, **TEXT, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('wrote 1 records (5 skipped)', result.stderr)
            self.assertEqual(out.stat().st_size, 112)


def v3_features(position, perspective):
    """HalfKA_hm の有効特徴量（src/nnue_features.h と同じ定義）。perspective は 0=先手, 1=後手。"""
    king = position.kings[perspective]
    mirror = False
    if king is None:
        bucket = nnue_v3.KING_BUCKETS - 1
    else:
        row, col = divmod(king if perspective == 0 else 80 - king, 9)
        mirror = col < 4
        bucket = row * 5 + (8 - col if mirror else col) - 4
    base = bucket * nnue_v3.FEATURES_PER_KING

    def square(sq):
        oriented = sq if perspective == 0 else 80 - sq
        return oriented - oriented % 9 + 8 - oriented % 9 if mirror else oriented

    features = [base + ((0 if side == perspective else 13) + kind) * 81 + square(sq)
                for side, kind, sq in position.board]
    if position.kings[1 - perspective] is not None:
        features.append(base + 26 * 81 + square(position.kings[1 - perspective]))
    for owner in (0, 1):
        for kind, count in enumerate(position.hands[owner]):
            for slot in range(min(count, HAND_LIMITS[kind])):
                features.append(base + 27 * 81 + (0 if owner == perspective else 38) +
                                (0, 18, 22, 26, 30, 34, 36)[kind] + slot)
    return features


def reference_eval(net, sfen):
    """SHIDNN01 v3/v4 の整数推論（src/nnue.cpp evaluate_v3_scalar）を NumPy で再現する。"""
    position = parse_sfen(sfen)
    stm = 0 if position.side == 'b' else 1
    accumulators, psqt = [], []
    for perspective in (0, 1):
        features = v3_features(position, perspective)
        accumulators.append(net.ft_bias.astype(np.int64) + net.ft_weights[features].astype(np.int64).sum(axis=0))
        psqt.append(net.psqt[features].astype(np.int64).sum(axis=0))
        assert np.abs(accumulators[-1]).max() < 2 ** 15, 'the engine accumulates in int16'
    material = sum(map(sum, position.hands)) + 2 * sum(kind >= 7 for _, kind, _ in position.board)
    bucket = sum(material > limit for limit in (0, 2, 4, 6, 8, 11, 14))
    order = (accumulators[stm], accumulators[1 - stm])
    if net.activation == 'screlu':
        l1 = np.concatenate([np.clip(a, 0, 127) ** 2 >> 7 for a in order])
    else:
        half = net.l1 // 2
        l1 = np.concatenate([np.clip(a[:half], 0, 127) * np.clip(a[half:], 0, 127) >> 7 for a in order])

    def layer(x, weights, bias):
        total = bias.astype(np.int64) + weights.astype(np.int64) @ x
        return np.where(total <= 0, 0, np.minimum(total >> 6, 127))

    hidden = layer(layer(l1, net.fc1_weights[bucket], net.fc1_bias[bucket]),
                   net.fc2_weights[bucket], net.fc2_bias[bucket])
    output = int(net.fc3_bias[bucket]) + int(net.fc3_weights[bucket].astype(np.int64) @ hidden)
    material_cp = int(psqt[stm][bucket] - psqt[1 - stm][bucket])

    def divide(value, divisor):  # C++ の整数除算（0 方向への切り捨て）
        return abs(value) // divisor * (1 if value >= 0 else -1)

    return divide(output, nnue_v3.FT_SCALE * nnue_v3.WEIGHT_SCALE) + divide(material_cp, nnue_v3.PSQT_SCALE) + net.tempo


@unittest.skipIf(np is None, 'NumPy is required for the NNUE v3 exporter tests')
class NnueV3ExportTests(unittest.TestCase):
    """PyTorch なしで、GPU 学習器と同じ量子化・書き出しのモデルをエンジンが読み、同じ値を返すことを確かめる。"""

    def positions(self):
        referee = ENGINE.resolve().parent / 'shidare_match_referee'
        if not referee.exists():
            self.skipTest('shidare_match_referee not built')
        rng, sfens = random.Random(11), []
        with Referee([str(referee)]) as judge:
            for _ in range(4):
                state = judge.state('position startpos')
                for ply in range(1, 121):
                    if state['outcome'] != 'none':
                        break
                    state = judge.state('move ' + rng.choice(sorted(state['legal'])))
                    if ply % 9 == 0:
                        sfens.append(state['sfen'])
        return sfens

    def random_weights(self, rng, l1, l2, activation):
        fc1_in = nnue_v3.fc1_inputs(l1, activation)
        weights = dict(ft_bias=rng.uniform(.05, .45, l1), ft_weights=rng.normal(0, .03, (nnue_v3.FEATURES, l1)),
                       psqt=rng.normal(0, .02, (nnue_v3.FEATURES, nnue_v3.BUCKETS)),
                       fc1_w=rng.normal(0, .25, (nnue_v3.BUCKETS, l2, fc1_in)),
                       fc1_b=rng.normal(0, .05, (nnue_v3.BUCKETS, l2)),
                       fc2_w=rng.normal(0, .3, (nnue_v3.BUCKETS, nnue_v3.L3, l2)),
                       fc2_b=rng.normal(0, .05, (nnue_v3.BUCKETS, nnue_v3.L3)),
                       fc3_w=rng.normal(0, .05, (nnue_v3.BUCKETS, nnue_v3.L3)),
                       fc3_b=rng.normal(0, .05, nnue_v3.BUCKETS))
        weights['ft_weights'][7, :3] = 9.0  # 範囲外は切り詰めて数える
        weights['fc2_w'][0, 0, :2] = -5.0
        return weights

    def test_exported_v3_and_v4_models_load_and_match_reference_eval(self):
        self.assertNotIn('torch', sys.modules)
        sfens = self.positions()
        self.assertGreater(len({sfen.split()[1] for sfen in sfens}), 1)
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as temp, LineProcess([str(ENGINE.resolve())]) as engine:
            engine.send('usi'); engine.until('usiok')
            for activation, l1, l2, version in (('pairwise', 64, 32, 3), ('screlu', 64, 64, 4)):
                with self.subTest(activation=activation, l2=l2):
                    net, clipped_ft, clipped_fc = nnue_v3.quantize(self.random_weights(rng, l1, l2, activation),
                                                                   activation)
                    self.assertEqual((clipped_ft, clipped_fc), (3, 2))
                    path = Path(temp) / f'{activation}.nnue'
                    info = nnue_v3.write(path, net)
                    data = path.read_bytes()
                    self.assertEqual(info['bytes'], len(data))
                    self.assertEqual(len(data), 36 + nnue_v3.payload_size(l1, l2, activation))
                    self.assertEqual(data[8:12], version.to_bytes(4, 'little'))
                    self.assertEqual(nnue_v3.encode(nnue_v3.read(path)), data)
                    engine.send(f'setoption name EvalFile value {path}')
                    engine.send('isready')
                    self.assertTrue(any('evaluation NNUE' in s for s in engine.until('readyok')))
                    values = set()
                    for sfen in sfens:
                        engine.send('position sfen ' + sfen)
                        engine.send('eval')
                        value = int(engine.until('info string eval ')[-1].split()[3])
                        self.assertEqual(value, reference_eval(net, sfen), sfen)
                        values.add(value)
                    self.assertGreater(len(values), len(sfens) // 2)
                    expected_last = reference_eval(net, sfens[-1])
                    # エンジンの値域を超える重みは書き出さない。
                    net.fc3_weights[0, 0] = nnue_v3.FC3_WEIGHT_LIMIT + 1
                    with self.assertRaisesRegex(ValueError, 'fc3_weights outside'):
                        nnue_v3.encode(net)
            # 読み込み失敗（存在しないファイル・非対応バージョン）時は直前の有効なモデルを保持し、<empty> で HCE へ戻す。
            last_sfen = sfens[-1]
            engine.send(f'setoption name EvalFile value {Path(temp) / "missing.nnue"}')
            engine.send('isready')
            self.assertTrue(any('load failed' in s for s in engine.until('readyok')))
            engine.send('position sfen ' + last_sfen)
            engine.send('eval')
            self.assertEqual(int(engine.until('info string eval ')[-1].split()[3]), expected_last)
            for unsupported_version in (1, 2, 5, 6):
                bad_path = Path(temp) / f'bad-v{unsupported_version}.nnue'
                bad_bytes = bytearray(data)
                bad_bytes[8:12] = struct.pack('<I', unsupported_version)
                bad_path.write_bytes(bad_bytes)
                engine.send(f'setoption name EvalFile value {bad_path}')
                engine.send('isready')
                self.assertTrue(any('load failed' in s for s in engine.until('readyok')))
            engine.send('setoption name EvalFile value <empty>')
            engine.send('isready')
            self.assertTrue(any('evaluation handcrafted' in s for s in engine.until('readyok')))

    def test_build_td_sidecars_retrace_propagation_and_jump_cutoff(self):
        import build_td_sidecars as td
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / 'sample.sdata'
            dst = Path(temp) / 'sample.td.i16'
            recs = np.zeros(5, dtype=td.SDATA_DTYPE)
            # Game 1: plies 30, 31, 32 drifting smoothly for Black (+100 -> +200 -> +300 in Black perspective)
            # Stored in STM perspective: ply30(b)=+100, ply31(w)=-200, ply32(b)=+300
            recs[0]['game_id'], recs[0]['ply'], recs[0]['stm'], recs[0]['score_cp'] = 1, 30, 0, 100
            recs[1]['game_id'], recs[1]['ply'], recs[1]['stm'], recs[1]['score_cp'] = 1, 31, 1, -200
            recs[2]['game_id'], recs[2]['ply'], recs[2]['stm'], recs[2]['score_cp'] = 1, 32, 0, 300
            # Game 2: big jump (+100 -> -900) must be cut off by max_jump=600
            recs[3]['game_id'], recs[3]['ply'], recs[3]['stm'], recs[3]['score_cp'] = 2, 40, 0, 100
            recs[4]['game_id'], recs[4]['ply'], recs[4]['stm'], recs[4]['score_cp'] = 2, 41, 1, 900
            recs.tofile(src)
            stats = td.compute_td_sidecar(src, dst, lam=0.86, gate_sigma=320.0, max_jump=600.0, max_gap=4)
            out = np.fromfile(dst, dtype=np.int16)
            self.assertEqual(stats['records'], 5)
            self.assertEqual(len(out), 5)
            # Ply 30 should shift upward toward +200/+300; ply 31 (White) should shift more negative toward -300
            self.assertGreater(int(out[0]), 150)
            self.assertLess(int(out[1]), -240)
            self.assertEqual(int(out[2]), 300)
            # Game 2 jump (1000 cp) must NOT propagate into ply 40
            self.assertEqual(int(out[3]), 100)
            self.assertEqual(int(out[4]), 900)

    def test_sdata_reader_batches_propagates_producer_exception(self):
        from shidare_tools import sdata as sdata_mod

        class FailingReader(sdata_mod.SdataReader):
            def __init__(self):
                self.calls = 0

            def next_batch(self):
                self.calls += 1
                if self.calls == 1:
                    return ('ok',)
                raise sdata_mod.SdataError('simulated prefetch failure')

        reader = FailingReader()
        seen = []
        with self.assertRaisesRegex(sdata_mod.SdataError, 'simulated prefetch failure'):
            for batch in reader.batches(prefetch=2):
                seen.append(batch)
        self.assertEqual(seen, [('ok',)])

    def test_sdata_stream_weights_partitioning_and_cleanup(self):
        library = ENGINE.resolve().parent / 'libshidare_sdata.so'
        if not library.exists():
            self.skipTest('libshidare_sdata.so not built')
        lib = sdata.load_library(library)
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / 's0.sdata', Path(temp) / 's1.sdata', Path(temp) / 's2.sdata']
            for source, path in enumerate(paths):
                with path.open('wb') as out:
                    for idx in range(40):
                        record = bytearray(112)
                        struct.pack_into('<HH', record, 0, (4 << 5) | 22, (76 << 5) | 8)
                        record[94:97] = bytes((76, 4, 2))
                        struct.pack_into('<hHQ', record, 100, 1000 * source + idx, 1, idx)
                        out.write(record)

            # Single-thread deterministic weighted streaming with zero-weight file skipped
            with sdata.SdataStream(lib, paths, 20, weights=[0.25, 0.75, 0.0],
                                   mirror_prob_pct=0, seed=42, threads=1, ring=2,
                                   return_sources=True) as stream1, \
                    sdata.SdataStream(lib, paths, 20, weights=[0.25, 0.75, 0.0],
                                      mirror_prob_pct=0, seed=42, threads=1, ring=2,
                                      return_sources=True) as stream2:
                it1, it2 = iter(stream1), iter(stream2)
                for _ in range(5):
                    b1, b2 = next(it1), next(it2)
                    for a1, a2 in zip(b1, b2):
                        self.assertTrue(np.array_equal(a1, a2))
                    stm_idx, stm_off, nstm_idx, nstm_off, buckets, scores, wdls, sources = b1
                    self.assertEqual(len(buckets), 20)
                    self.assertEqual(int(np.sum(sources == 0)), 5)
                    self.assertEqual(int(np.sum(sources == 1)), 15)
                    self.assertEqual(int(np.sum(sources == 2)), 0)
                    self.assertTrue(np.all((scores[sources == 0] >= 0) & (scores[sources == 0] < 40)))
                    self.assertTrue(np.all((scores[sources == 1] >= 1000) & (scores[sources == 1] < 1040)))
                    self.assertTrue(np.all((stm_idx >= 0) & (stm_idx < nnue_v3.FEATURES)))
                    self.assertTrue(np.all((nstm_idx >= 0) & (nstm_idx < nnue_v3.FEATURES)))

            # Multi-thread early exit and clean shutdown
            with sdata.SdataStream(lib, paths[:2], 16, threads=3, ring=2) as mt_stream:
                it = iter(mt_stream)
                batch = next(it)
                self.assertEqual(len(batch), 7)
                self.assertEqual(len(batch[4]), 16)

            # Corrupt and truncated files must be rejected immediately on open
            bad = Path(temp) / 'bad.sdata'
            bad.write_bytes(b'\xff' * 112)
            with self.assertRaisesRegex(sdata.SdataError, 'out-of-range'):
                sdata.SdataStream(lib, [paths[0], bad], 16, threads=1)
            trunc = Path(temp) / 'trunc.sdata'
            trunc.write_bytes(paths[0].read_bytes()[:-3])
            with self.assertRaisesRegex(sdata.SdataError, 'multiple of 112'):
                sdata.SdataStream(lib, [trunc], 16, threads=1)

    def test_multipv_sibling_group_datagen_reader_and_stream(self):
        import subprocess
        datagen = ENGINE.resolve().parent / 'shidare_datagen'
        library = ENGINE.resolve().parent / 'libshidare_sdata.so'
        if not datagen.exists() or not library.exists():
            self.skipTest('shidare_datagen or libshidare_sdata.so not built')
        lib = sdata.load_library(library)
        with tempfile.TemporaryDirectory() as temp:
            mpv1 = Path(temp) / 'groups1.mpv'
            mpv2 = Path(temp) / 'groups2.mpv'
            for dst in (mpv1, mpv2):
                res = subprocess.run([
                    str(datagen), '--mpv-output', str(dst), '--mpv-groups', '24',
                    '--threads', '1', '--nodes', '300', '--mpv-nodes', '500', '--depth', '5',
                    '--mpv-width', '4', '--mpv-prob', '1.0', '--mpv-min-ply', '4',
                    '--min-random-plies', '2', '--max-random-plies', '2', '--seed', '4242',
                ], check=True, capture_output=True, **TEXT, timeout=60)
                self.assertIn('24 mpv_groups', res.stderr)
            self.assertEqual(mpv1.stat().st_size, 24 * 584)
            self.assertEqual(mpv1.read_bytes(), mpv2.read_bytes())

            raw = np.fromfile(mpv1, dtype=sdata.SDATA_MPV_DTYPE)
            self.assertEqual(len(raw), 24)
            self.assertTrue(np.all((raw['num_children'] >= 2) & (raw['num_children'] <= 4)))
            for row in raw:
                k = int(row['num_children'])
                scores = row['child_scores_cp'][:k]
                self.assertTrue(np.all(np.diff(scores) <= 0), f'MultiPV scores not sorted descending: {scores}')
                self.assertEqual(int(row['root']['score_cp']), int(scores[0]))

            with sdata.MpvReader(lib, [mpv1], 8, validation=False, val_percent=25, mirror_prob_pct=0, seed=1) as tr, \
                    sdata.MpvReader(lib, [mpv1], 8, validation=True, val_percent=25, mirror_prob_pct=0, seed=1) as va:
                self.assertEqual(tr.count + va.count, 24)
                batches = list(tr.batches())
                self.assertEqual(sum(b['num_groups'] for b in batches), tr.count)
                for b in batches:
                    g = b['num_groups']
                    num_pos = len(b['buckets'])
                    self.assertGreaterEqual(num_pos, 3 * g)
                    self.assertLessEqual(num_pos, 5 * g)
                    self.assertEqual(b['stm_off'][0], 0)
                    self.assertTrue(np.all(np.diff(np.append(b['stm_off'], len(b['stm_idx']))) > 0))
                    self.assertTrue(np.all((b['stm_idx'] >= 0) & (b['stm_idx'] < nnue_v3.FEATURES)))
                    self.assertTrue(np.all((b['best_to_sq'] >= 0) & (b['best_to_sq'] < 81)))
                    self.assertTrue(np.all((b['best_from_drop'] >= 0) & (b['best_from_drop'] < 88)))
                    self.assertTrue(np.all((b['best_action'] >= 0) & (b['best_action'] < 28)))
                    for gi in range(g):
                        cnt = int(b['child_counts'][gi])
                        self.assertIn(cnt, (2, 3, 4))
                        self.assertTrue(np.all((b['child_pos_idx'][gi, :cnt] >= g) &
                                               (b['child_pos_idx'][gi, :cnt] < num_pos)))
                        self.assertEqual(set(b['child_signs'][gi, :cnt].tolist()) <= {-1.0, 1.0}, True)
                        self.assertTrue(np.all(b['child_signs'][gi, cnt:] == 0.0))

            # Horizontal mirror=100% must mirror oriented squares consistently
            with sdata.MpvReader(lib, [mpv1], 24, mirror_prob_pct=0, seed=1) as r0, \
                    sdata.MpvReader(lib, [mpv1], 24, mirror_prob_pct=100, seed=1) as r100:
                b0, b100 = r0.next_batch(), r100.next_batch()
                mir = lambda sq: (sq // 9) * 9 + (8 - (sq % 9))
                self.assertTrue(np.array_equal(mir(b0['best_to_sq']), b100['best_to_sq']))
                board_mask = b0['best_from_drop'] < 81
                self.assertTrue(np.array_equal(mir(b0['best_from_drop'][board_mask]),
                                               b100['best_from_drop'][board_mask]))
                self.assertTrue(np.array_equal(b0['best_from_drop'][~board_mask],
                                               b100['best_from_drop'][~board_mask]))

            with sdata.MpvStream(lib, [mpv1], 10, mirror_prob_pct=50, seed=7, threads=2, ring=2) as st:
                it = iter(st)
                sb = next(it)
                self.assertEqual(sb['num_groups'], 10)
                self.assertGreaterEqual(len(sb['buckets']), 30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    args, remaining = parser.parse_known_args()
    ENGINE = args.engine
    unittest.main(argv=[sys.argv[0]] + remaining)
