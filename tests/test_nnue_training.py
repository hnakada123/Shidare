#!/usr/bin/env python3
"""CPU training/export and Python/C++ integer inference interoperability."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
try:
    import numpy as np
    import train_nnue as trainer
    import nnue_data
except ImportError:
    np = None

from shidare_tools.usi import LineProcess
from shidare_tools.engines import Teacher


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
            args = argparse.Namespace(data=dataset, output=root / 'net.nnue', hidden=64, force=False,
                                      validation_fraction=.3, epochs=1, batch_size=16, learning_rate=.003, seed=42)
            report = trainer.train(args)
            self.assertEqual(report['hidden'], 64)
            self.assertEqual(report['training_positions'], len(y))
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
            args = argparse.Namespace(data=data, output=path, force=False, validation_fraction=.25,
                                      epochs=3, batch_size=4, learning_rate=.01, seed=42)
            report = trainer.train(args)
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
            args = argparse.Namespace(data=path, output=Path(temp) / 'net.nnue', force=False,
                                      validation_fraction=.2, epochs=1, batch_size=4, learning_rate=.01, seed=1)
            with self.assertRaisesRegex(ValueError, 'two source games'):
                trainer.train(args)

    def test_shidare_datagen_and_sdata_loader(self):
        import ctypes, subprocess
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
            lib = ctypes.CDLL(str(sdata_so))
            lib.sdata_open.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
            lib.sdata_open.restype = ctypes.c_void_p
            lib.sdata_count.argtypes = [ctypes.c_void_p]
            lib.sdata_count.restype = ctypes.c_uint64
            lib.sdata_close.argtypes = [ctypes.c_void_p]
            paths = (ctypes.c_char_p * 1)(str(out).encode('utf-8'))
            h_tr = lib.sdata_open(paths, 1, 0, 20, 1)
            h_va = lib.sdata_open(paths, 1, 1, 20, 1)
            try:
                self.assertEqual(int(lib.sdata_count(h_tr)) + int(lib.sdata_count(h_va)), 64)
            finally:
                lib.sdata_close(h_tr)
                lib.sdata_close(h_va)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    args, remaining = parser.parse_known_args()
    ENGINE = args.engine
    unittest.main(argv=[sys.argv[0]] + remaining)
