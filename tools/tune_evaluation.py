#!/usr/bin/env python3
"""Fit Shidare's ten HCE weights to black-perspective teacher scores.

Input JSONL is shared with generate_teacher.py/train_nnue.py:
{"sfen": "...", "score_cp": 123, "source_game": "game-id"}.
A source game belongs entirely to training or validation. Duplicate positions
are removed before splitting. The output is a candidate, never auto-installed;
teacher-score error does not establish a gain in playing strength.
Requires NumPy and SciPy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from shidare_tools.files import digest_file
from shidare_tools.usi import LineProcess

FEATURE_NAMES = ('material', 'piece_square', 'mobility', 'camp', 'hanging',
                 'rook_confinement', 'hand_bonus', 'king_safety', 'check', 'tempo')


class FeatureEngine(LineProcess):
    def __init__(self, executable):
        super().__init__([str(executable.resolve())])
        try:
            self.send('usi')
            self.until('usiok')
            self.send('isready')
            self.until('readyok', timeout=120)
        except BaseException:
            self.close()
            raise

    def extract(self, sfen):
        self.send('position sfen ' + sfen)
        self.send('eval features')
        prefix = 'info string eval_features '
        lines = self.until(prefix, timeout=30)
        result = json.loads(lines[-1][len(prefix):])
        if result.get('perspective') != 'black' or tuple(result.get('names', ())) != FEATURE_NAMES:
            raise ValueError('Engine evaluation feature schema differs from tuner')
        if result.get('sfen', '').split() != sfen.split():
            raise ValueError('Engine rejected or changed the input SFEN: ' + sfen)
        values = np.asarray(result.get('values', ()), dtype=float)
        if values.shape != (len(FEATURE_NAMES),) or not np.isfinite(values).all():
            raise ValueError('Invalid feature vector returned by engine')
        return values


def load_data(path):
    rows, seen = [], set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        fields = row['sfen'].split()
        if (len(fields) != 4 or fields[1] not in ('b', 'w') or
                not fields[3].isdigit() or int(fields[3]) < 1 or
                '\n' in row['sfen'] or '\r' in row['sfen']):
            raise ValueError(f'Line {number}: invalid SFEN')
        score = float(row['score_cp'])
        source = row.get('source_game')
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f'Line {number}: source_game must be a nonempty string')
        if not math.isfinite(score) or abs(score) >= 29000:
            raise ValueError(f'Line {number}: expected a finite nondecisive CP score')
        if row.get('perspective', 'black') != 'black':
            raise ValueError(f'Line {number}: scores must be from Black\'s perspective')
        key = ' '.join(fields[:3])
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(sfen=' '.join(fields), source_game=source, score_cp=score))
    if not rows:
        raise ValueError('No teacher positions')
    return rows


def split_games(rows, fraction, seed):
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('validation-fraction must be between 0 and 1')
    groups = sorted({row['source_game'] for row in rows})
    if len(groups) < 2:
        raise ValueError('At least two source games are required')
    np.random.default_rng(seed).shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
    validation = set(groups[:count])
    return np.asarray([row['source_game'] in validation for row in rows]), validation


def fit_weights(features, scores, ridge):
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('ridge must be finite and positive')
    x, y = np.asarray(features, dtype=float), np.asarray(scores, dtype=float)
    if (x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or not len(x) or
            y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Invalid regression data')
    # Scale residuals in CP and shrink coefficients toward the original all-ones
    # model. Inactive/collinear features remain well conditioned by the prior.
    scale = 600 * math.sqrt(len(x))
    strength = math.sqrt(ridge)
    matrix = np.vstack((x / scale, strength * np.eye(len(FEATURE_NAMES))))
    target = np.concatenate((y / scale, np.full(len(FEATURE_NAMES), strength)))
    result = lsq_linear(matrix, target, bounds=(0, 4), tol=1e-12)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError('Weight fitting failed: ' + result.message)
    return result.x


def write_weights(path, weights):
    values = np.asarray(weights, dtype=float)
    if (values.shape != (len(FEATURE_NAMES),) or not np.isfinite(values).all() or
            np.any(values < 0) or np.any(values > 4)):
        raise ValueError('Weights must contain ten finite coefficients in [0, 4]')
    path.parent.mkdir(parents=True, exist_ok=True)
    text = 'SHIDARE_HCE 1\n' + ''.join(f'{name} {value:.17g}\n'
                                     for name, value in zip(FEATURE_NAMES, values))
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def tune(args):
    report_path = args.output.with_suffix(args.output.suffix + '.json')
    artifacts = (args.output, report_path)
    if any(path.exists() for path in artifacts) and not args.force:
        raise ValueError('Output or report exists; choose a new path or use --force')
    protected = {args.data.resolve(), args.engine.resolve()}
    if any(path.resolve() in protected for path in (*artifacts, args.output.with_name(args.output.name + '.tmp'))):
        raise ValueError('Output artifacts must differ from input data and engine')
    if not math.isfinite(args.ridge) or args.ridge <= 0:
        raise ValueError('ridge must be finite and positive')
    frozen = {name: digest_file(path) for name, path in (('data', args.data), ('engine', args.engine))}
    rows = load_data(args.data)
    validation, validation_games = split_games(rows, args.validation_fraction, args.seed)
    with FeatureEngine(args.engine) as engine:
        x = np.asarray([engine.extract(row['sfen']) for row in rows])
    y = np.asarray([row['score_cp'] for row in rows])
    weights = fit_weights(x[~validation], y[~validation], args.ridge)
    for name, path in (('data', args.data), ('engine', args.engine)):
        if digest_file(path) != frozen[name]:
            raise RuntimeError(name + ' changed during tuning')
    write_weights(args.output, weights)

    def metrics(mask, coefficients):
        residual = x[mask] @ coefficients - y[mask]
        return dict(mse_cp=float(np.mean(residual ** 2)), mae_cp=float(np.mean(np.abs(residual))))

    report = dict(schema_version=1, perspective='black', feature_names=list(FEATURE_NAMES),
                  seed=args.seed, ridge=args.ridge, engine_sha256=frozen['engine'],
                  data_sha256=frozen['data'], weights_sha256=digest_file(args.output),
                  weights=weights.tolist(), position_deduplicated=True,
                  training_positions=int((~validation).sum()), validation_positions=int(validation.sum()),
                  training_games=sorted({row['source_game'] for row in rows} - validation_games),
                  validation_games=sorted(validation_games),
                  baseline=dict(training=metrics(~validation, np.ones(len(FEATURE_NAMES))),
                                validation=metrics(validation, np.ones(len(FEATURE_NAMES)))),
                  fitted=dict(training=metrics(~validation, weights), validation=metrics(validation, weights)),
                  limitations=['Teacher-score fit only; playing strength needs paired matches',
                               'Validation data is evaluated but never used to fit the weights'])
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation-fraction', type=float, default=.2)
    parser.add_argument('--ridge', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--force', action='store_true')
    tune(parser.parse_args())
