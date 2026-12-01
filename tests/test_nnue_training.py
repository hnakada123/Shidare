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
except ImportError:
    np = None

from build_book import LineProcess
from generate_teacher import Teacher


ENGINE = None


@unittest.skipIf(np is None, 'NumPy is required for CPU trainer tests')
class TrainingTests(unittest.TestCase):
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    args, remaining = parser.parse_known_args()
    ENGINE = args.engine
    unittest.main(argv=[sys.argv[0]] + remaining)
