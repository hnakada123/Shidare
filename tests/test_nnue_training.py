#!/usr/bin/env python3
"""CPU training/export and Python/C++ integer inference interoperability."""
import argparse
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

from tool_imports import TEXT  # tools/ も import 経路に入る
try:
    import numpy as np
    import train_nnue as trainer
    import nnue_data
except ImportError:
    np = None

from shidare_tools.usi import LineProcess
from shidare_tools.engines import Referee, Teacher
from shidare_tools.teacher_data import HAND_LIMITS, parse_sfen
if np is not None:
    from shidare_tools import nnue_v3, sdata


ENGINE = None


@unittest.skipIf(np is None, 'NumPy is required for CPU trainer tests')
class TrainingTests(unittest.TestCase):
    def test_configurable_tail_score_clipping_is_frozen_in_prepared_data(self):
        rows = [dict(sfen=f'4k4/9/9/9/9/9/9/9/4K4 b {n}P 1',
                     source_game=f'tail-{n}', score_cp=7000 if n == 1 else -4500)
                for n in range(1, 19)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'scores.jsonl'
            source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            manifest = nnue_data.prepare([source], root / 'data', seed=42, score_clip_cp=6000)
            self.assertEqual(manifest['score_clip_cp'], 6000)
            self.assertEqual(manifest['clipped_positions'], 1)
            _, y, _, vy, _ = nnue_data.open_prepared(root / 'data')
            values = np.concatenate((y, vy)) * 600 + 12
            del y, vy  # memmap を閉じる（開いたままだと Windows では一時ディレクトリを消せない）
            np.testing.assert_allclose(sorted(values), [-4500] * 17 + [6000], atol=.001)
            with self.assertRaisesRegex(ValueError, 'score_clip'):
                nnue_data.prepare([source], root / 'bad', score_clip_cp=30000)

    def test_reflection_and_augmented_validation_deduplication(self):
        original = '3k5/9/2+p6/9/6P2/9/9/9/5K3 b 2PSr 12'
        reflected = '5k3/9/6+p2/9/2P6/9/9/9/3K5 b rS2P 87'
        a, key_a = nnue_data.features(original, with_key=True, mirror_key=True)
        b, key_b = nnue_data.features(reflected, with_key=True, mirror_key=True)
        self.assertEqual(key_a, key_b)
        padded = np.full((2, 38), trainer.FEATURES, dtype=np.int32)
        for side in (0, 1):
            padded[side, :len(a[side])] = a[side]
        mirrored = nnue_data.mirror_indices(padded)
        np.testing.assert_array_equal(nnue_data.mirror_indices(mirrored), padded)
        self.assertGreater(trainer.feature_coverage(padded[None], mirrored[None])['validation_unseen_feature_fraction'], 0)
        self.assertEqual(trainer.feature_coverage(padded[None], mirrored[None], True)['validation_unseen_feature_fraction'], 0)
        for side in (0, 1):
            self.assertEqual(sorted(mirrored[side][mirrored[side] != trainer.FEATURES].tolist()), sorted(b[side]))
        # Mirrored copies assigned to different games must not enter opposite splits.
        rows = [dict(sfen=sfen, source_game=game, score_cp=100) for sfen, game in
                ((original, 'original'), (reflected, 'reflected'))]
        rows += [dict(sfen=f'4k4/9/9/9/9/9/9/9/4K4 b {n}P 1',
                      source_game=f'extra{n}', score_cp=n * 100) for n in range(1, 19)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / 'teacher.jsonl'
            data.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            report = nnue_data.prepare([data], root / 'data', seed=42)
            self.assertEqual(report['duplicates_removed'], 1)
            self.assertTrue(report['horizontal_mirror_deduplicated'])

    def test_loss_gradients_and_sparse_adam_row_clocks(self):
        pred = np.array([-3., -.2, .4, 2.5])
        target = np.array([1., .3, -.1, -1.])
        for kind in ('mse', 'huber', 'sigmoid'):
            _, gradient = trainer.objective(pred, target, kind)
            for index in range(len(pred)):
                plus, minus = pred.copy(), pred.copy()
                plus[index] += 1e-5
                minus[index] -= 1e-5
                numerical = (trainer.objective(plus, target, kind)[0] -
                             trainer.objective(minus, target, kind)[0]) / 2e-5
                self.assertAlmostEqual(gradient[index], numerical, places=7)
        weights = np.zeros((3, 2), dtype=np.float32)
        optimizer = trainer.SparseAdam(weights)
        for _ in range(8):
            optimizer.update(weights, np.ones((1, 2)), .01, np.array([0]))
        optimizer.update(weights, np.ones((1, 2)), .01, np.array([1]))
        np.testing.assert_allclose(weights[1], [-.01, -.01], atol=1e-6)
        np.testing.assert_array_equal(weights[2], [0, 0])

    def test_factorized_export_equivalence_and_shared_generalization(self):
        rng = np.random.default_rng(18)
        hidden = 32
        weights = np.zeros((trainer.FEATURES + 1, hidden), dtype=np.float32)
        shared = rng.normal(0, .01, (trainer.PER_KING + 1, hidden)).astype(np.float32)
        shared[-1] = 0
        pieces = rng.normal(0, .01, (27, hidden)).astype(np.float32)
        pieces[-1] = 0
        bias = np.full(hidden, .5, np.float32)
        output = rng.normal(0, .03, hidden).astype(np.float32)
        x = np.array([[[21, trainer.FEATURES], [99, trainer.FEATURES]],
                      [[21 + trainer.PER_KING * 73, trainer.FEATURES],
                       [99 + trainer.PER_KING * 10, trainer.FEATURES]]])
        prediction = trainer.forward(x, weights, bias, output, shared, pieces=pieces)[0]
        self.assertEqual(prediction[0], prediction[1])  # unseen king buckets share a prior
        folded = weights.copy()
        folded[:trainer.FEATURES].reshape(82, trainer.PER_KING, hidden)[:] += shared[None, :trainer.PER_KING]
        folded[:trainer.FEATURES].reshape(82, trainer.PER_KING, hidden)[:] += pieces[trainer.piece_indices(np.arange(trainer.PER_KING))][None]
        np.testing.assert_allclose(trainer.forward(x, folded, bias, output)[0], prediction, atol=1e-7)
        with tempfile.TemporaryDirectory() as temp:
            wi, bi, oi = trainer.export(Path(temp) / 'factor.nnue', folded, bias, output)
            qweights = np.vstack((wi.astype(np.int64), np.zeros((1, hidden), np.int64)))
            act = np.clip(qweights[x].sum(axis=2) + bi, 0, 127)
            expected = np.trunc((act[:, 0] - act[:, 1]) @ oi.astype(np.int64) / 4096) / 600
            np.testing.assert_array_equal(trainer.forward(x, weights, bias, output, shared, True, pieces)[0], expected)
        # Board/hand ownership and promotions must map to the right shared type.
        np.testing.assert_array_equal(trainer.piece_indices(np.array([
            0, 13 * 81, 7 * 81, 26 * 81, 26 * 81 + 37, 26 * 81 + 38, trainer.FEATURES])),
            [0, 13, 7, 0, 6, 13, 26])

    def test_prepared_data_deduplication_and_bounded_shuffle(self):
        a, ak = trainer.features('4k4/9/9/9/9/9/9/9/4K4 b 2PS 1', with_key=True)
        b, bk = trainer.features('4k4/9/9/9/9/9/9/9/4K4 b S2P 99', with_key=True)
        self.assertEqual((a, ak), (b, bk))
        rows = [dict(sfen=f'4k4/9/9/9/9/9/9/9/4K4 {side} {count}P 1',
                     source_game=f'game-{count}', score_cp=count * 50)
                for count in range(1, 19) for side in ('b', 'w')]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'data.jsonl'
            source.write_text(''.join(json.dumps(r) + '\n' for r in rows + rows[:2]))
            dataset = root / 'prepared'
            manifest = nnue_data.prepare([source], dataset, seed=42, validation_fraction=.3)
            self.assertEqual(manifest['duplicates_removed'], 2)
            x, y, vx, vy, _ = nnue_data.open_prepared(dataset)
            self.assertEqual(len(y) + len(vy), len(rows))
            train = np.memmap(dataset / 'train.bin', dtype=nnue_data.RECORD, mode='r')
            val = np.memmap(dataset / 'validation.bin', dtype=nnue_data.RECORD, mode='r')
            self.assertTrue(set(train['game']).isdisjoint(val['game']))
            for indices, targets in ((x, y), (vx, vy)):
                for active, target in zip(indices, targets):
                    expected = next(r for r in rows if all(
                        list(active[s][active[s] != trainer.FEATURES]) == trainer.features(r['sfen'])[s]
                        for s in (0, 1)) and abs((r['score_cp'] - (12 if r['sfen'].split()[1] == 'b' else -12)) / 600 - target) < 1e-6)
                    self.assertIsNotNone(expected)
            order = np.concatenate(list(nnue_data.shuffled_batches(103, 7, np.random.default_rng(9), 20)))
            self.assertEqual(sorted(order.tolist()), list(range(103)))
            report = trainer.train(dataset, root / 'net.nnue', hidden=64, validation_fraction=.3, epochs=1,
                                   batch_size=16, learning_rate=.003, seed=42)
            self.assertEqual(report['hidden'], 64)
            self.assertEqual(report['training_positions'], len(y))
            # memmap の参照を残すとファイルが開いたままになり、Windows では一時ディレクトリを消せない。
            del x, y, vx, vy, train, val, indices, targets, active, target
            # A damaged shard must fail before training reads any features.
            with (dataset / 'train.bin').open('r+b') as file:
                file.write(b'xxxx')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                nnue_data.open_prepared(dataset)

    def test_wide_network_export_parity_and_legacy_rejection(self):
        import struct
        sfen = '4k4/9/9/9/4P4/9/9/9/4K4 b P 1'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for hidden in (64, 256, 512):
                with self.subTest(hidden=hidden):
                    weights = np.zeros((trainer.FEATURES + 1, hidden), dtype=np.float32)
                    active = trainer.features(sfen)
                    weights[active[0]] = np.linspace(-.2, .2, hidden)
                    bias = np.full(hidden, .5, dtype=np.float32)
                    output = np.linspace(-.2, .2, hidden, dtype=np.float32)
                    path = root / 'wide.nnue'
                    wi, bi, oi = trainer.export(path, weights, bias, output)
                    accum = np.stack([wi[f].astype(np.int64).sum(axis=0) + bi for f in active])
                    clipped = np.clip(accum, 0, 127)
                    expected = int(np.trunc((clipped[0] - clipped[1]) @ oi.astype(np.int64) / 4096)) + 12
                    with LineProcess([str(ENGINE.resolve())]) as engine:
                        engine.send('usi'); engine.until('usiok')
                        engine.send(f'setoption name EvalFile value {path}')
                        engine.send('isready')
                        self.assertTrue(any('evaluation NNUE' in s for s in engine.until('readyok')))
                        engine.send('position sfen ' + sfen); engine.send('eval')
                        self.assertEqual(int(engine.until('info string eval ')[-1].split()[3]), expected)
                        with path.open('r+b') as file:
                            file.seek(8); file.write(struct.pack('<I', 1))
                        engine.send(f'setoption name EvalFile value {path}')
                        engine.send('isready')
                        self.assertTrue(any('load failed' in s for s in engine.until('readyok')))
                    del weights, wi

    def test_features_train_export_and_engine(self):
        samples = [
            ('4k4/9/9/9/4P4/9/9/9/4K4 b - 1', 'a', 120),
            ('4k4/9/9/4P4/9/9/9/9/4K4 w - 2', 'a', 130),
            ('4k4/9/9/9/9/4p4/9/9/4K4 b - 1', 'b', -130),
            ('4k4/9/9/9/9/9/4p4/9/4K4 w - 2', 'b', -140),
            ('4k4/9/9/9/9/9/9/9/4K4 b P 1', 'c', 118),
            ('4k4/9/9/9/9/9/9/9/4K4 w p 1', 'c', -118),
            ('4k4/9/9/9/4+P4/9/9/9/4K4 b - 1', 'd', 550),
            ('4k4/9/9/9/4+p4/9/9/9/4K4 w - 1', 'd', -550),
        ]
        first = trainer.features(samples[0][0])
        self.assertEqual(first[0], [76 * trainer.PER_KING + 40])
        self.assertEqual(first[1], [76 * trainer.PER_KING + 13 * 81 + 40])
        with tempfile.TemporaryDirectory(prefix='shidare-train-') as temp:
            directory = Path(temp)
            data, path = directory / 'teacher.jsonl', directory / 'trained.nnue'
            data.write_text(''.join(json.dumps(dict(sfen=sfen, source_game=game, score_cp=score)) + '\n'
                                    for sfen, game, score in samples))
            report = trainer.train(data, path, validation_fraction=.25, epochs=3, batch_size=4,
                                   learning_rate=.01, seed=42)
            self.assertTrue(path.is_file())
            self.assertTrue(set(report['training_games']).isdisjoint(report['validation_games']))
            self.assertLess(report['epochs'][-1]['train_mse_cp'], report['initial']['train_mse_cp'])
            self.assertTrue(np.isfinite(report['quantized_validation_mse_cp']))

            # Quantized weights are deliberately nonzero, so this catches feature
            # order, perspective, hand-slot, promotion, endianness and scale bugs.
            rng = np.random.default_rng(5)
            weights = rng.normal(0, .04, (trainer.FEATURES + 1, trainer.HIDDEN)).astype(np.float32)
            weights[-1] = 0
            bias = np.linspace(.3, .7, trainer.HIDDEN, dtype=np.float32)
            output = rng.normal(0, .1, trainer.HIDDEN).astype(np.float32)
            wi, bi, oi = trainer.export(directory / 'parity.nnue', weights, bias, output)
            with LineProcess([str(ENGINE.resolve())]) as engine:
                engine.send('usi')
                engine.until('usiok')
                engine.send('setoption name USI_OwnBook value false')
                engine.send(f'setoption name EvalFile value {directory / "parity.nnue"}')
                engine.send('isready')
                self.assertTrue(any('evaluation NNUE' in s for s in engine.until('readyok')))
                for sfen, _, _ in samples:
                    active = trainer.features(sfen)
                    accum = np.stack([wi[f].astype(np.int64).sum(axis=0) + bi for f in active])
                    clipped = np.clip(accum, 0, 127)
                    black = int(np.trunc((clipped[0] - clipped[1]) @ oi.astype(np.int64) / 4096))
                    expected = (black if sfen.split()[1] == 'b' else -black) + 12
                    engine.send('position sfen ' + sfen)
                    engine.send('eval')
                    line = engine.until('info string eval ')[-1]
                    self.assertEqual(int(line.split()[3]), expected, sfen)
                # A failed load keeps the previously accepted model usable.
                engine.send(f'setoption name EvalFile value {directory / "missing.nnue"}')
                engine.send('isready')
                self.assertTrue(any('load failed' in s for s in engine.until('readyok')))
                engine.send('eval')
                self.assertEqual(int(engine.until('info string eval ')[-1].split()[3]), expected)
                engine.send('setoption name EvalFile value <empty>')
                engine.send('isready')
                self.assertTrue(any('evaluation handcrafted' in s for s in engine.until('readyok')))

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

    def test_invalid_data_and_single_game_rejected(self):
        for sfen in ('9/9 b - 1', '4k4/9/9/9/9/9/9/9/4K4 b 19P 1',
                     '4k4/9/9/9/9/9/9/9/4K4 b 0P 1'):
            with self.assertRaises(ValueError):
                trainer.features(sfen)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'data.jsonl'
            path.write_text(json.dumps(dict(sfen='4k4/9/9/9/9/9/9/9/4K4 b P 1', score_cp=100, source_game='only')))
            with self.assertRaisesRegex(ValueError, 'two source games'):
                trainer.train(path, Path(temp) / 'net.nnue', validation_fraction=.2, epochs=1, batch_size=4,
                              learning_rate=.01, seed=1)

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
                    # エンジンの値域を超える重みは書き出さない。
                    net.fc3_weights[0, 0] = nnue_v3.FC3_WEIGHT_LIMIT + 1
                    with self.assertRaisesRegex(ValueError, 'fc3_weights outside'):
                        nnue_v3.encode(net)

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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    args, remaining = parser.parse_known_args()
    ENGINE = args.engine
    unittest.main(argv=[sys.argv[0]] + remaining)
