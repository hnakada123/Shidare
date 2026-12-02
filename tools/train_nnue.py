#!/usr/bin/env python3
"""Train Shidare's quantized 32..512-unit king-conditioned NNUE on a CPU (NumPy).

Input JSONL: {"sfen": "...", "score_cp": 123, "source_game": "game-id"}.
Scores are ALWAYS Black's perspective, with a pawn near 100. No default model
is installed: validation loss is not a playing-strength measurement.
"""
import argparse
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from shidare_tools.files import digest_file

from nnue_data import (HIDDEN, PER_KING, FEATURES, SCALE, CP_SCALE, features,
                       open_prepared, shuffled_batches, mirror_indices)


def load_data(path):
    rows, seen = [], set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('perspective', 'black') != 'black':
            raise ValueError(f'Line {number}: expected Black-perspective scores')
        active, key = features(row['sfen'], with_key=True, mirror_key=True)
        score = float(row['score_cp'])
        if not np.isfinite(score) or abs(score) >= 29000:
            raise ValueError(f'Line {number}: nonfinite or decisive score cannot be a CP target')
        if not isinstance(row.get('source_game'), str) or not row['source_game'].strip():
            raise ValueError(f'Line {number}: source_game is required for disjoint validation')
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(row, features=active, score_cp=score))
    if not rows:
        raise ValueError('No training positions')
    return rows


def dataset_arrays(rows, score_clip_cp=3000):
    width = max(len(f) for row in rows for f in row['features'])
    indices = np.full((len(rows), 2, width), FEATURES, dtype=np.int32)
    for i, row in enumerate(rows):
        for side in (0, 1):
            indices[i, side, :len(row['features'][side])] = row['features'][side]
    tempo = np.array([12 if r['sfen'].split()[1] == 'b' else -12 for r in rows], dtype=np.float32)
    targets = (np.clip([r['score_cp'] for r in rows], -score_clip_cp, score_clip_cp) - tempo) / CP_SCALE
    return indices, targets.astype(np.float32)


def shared_indices(indices):
    return np.where(indices == FEATURES, PER_KING, indices % PER_KING)


def piece_indices(indices):
    local = indices % PER_KING
    hand = local - 26 * 81
    kind = np.searchsorted((18, 22, 26, 30, 34, 36, 38), hand % 38, side='right')
    return np.where(indices == FEATURES, 26,
                    np.where(local < 26 * 81, local // 81, hand // 38 * 13 + kind))


def forward(indices, weights, bias, output, shared=None, quantized=False, pieces=None):
    values = weights[indices]
    if shared is not None:
        values = values + shared[shared_indices(indices)]
    if pieces is not None:
        values = values + pieces[piece_indices(indices)]
    if quantized:
        pre = np.clip(np.rint(values * SCALE), -4096, 4096).astype(np.int64).sum(axis=2)
        pre += np.clip(np.rint(bias * SCALE), -1000000, 1000000).astype(np.int64)
        active = np.clip(pre, 0, 127)
        difference = active[:, 0] - active[:, 1]
        qoutput = np.clip(np.rint(output * CP_SCALE * SCALE), -16384, 16384).astype(np.int64)
        return np.trunc(difference @ qoutput / (SCALE * SCALE)) / CP_SCALE, pre, difference
    pre = values.sum(axis=2) + bias
    active = np.clip(pre, 0, 127 / SCALE)
    difference = active[:, 0] - active[:, 1]
    return difference @ output, pre, difference


def objective(prediction, target, kind='huber', huber_delta=600.0):
    """Mean loss and derivative with respect to the normalized CP prediction."""
    error = prediction - target
    if kind == 'mse':
        values, derivative = error * error, 2 * error
    elif kind == 'huber':
        delta = huber_delta / CP_SCALE
        values = np.where(abs(error) <= delta, error * error, 2 * delta * abs(error) - delta * delta)
        derivative = 2 * np.clip(error, -delta, delta)
    elif kind == 'sigmoid':
        # A bounded teacher-score target, not an empirically calibrated win probability.
        p = 1 / (1 + np.exp(-np.clip(prediction, -40, 40)))
        t = 1 / (1 + np.exp(-np.clip(target, -40, 40)))
        values, derivative = (p - t) ** 2, 2 * (p - t) * p * (1 - p)
    else:
        raise ValueError('Unsupported loss')
    return float(np.mean(values)), derivative / len(prediction)


def embedding_gradient(indices, hidden_gradient, padding):
    used, inverse = np.unique(indices.ravel(), return_inverse=True)
    result = np.zeros((len(used), hidden_gradient.shape[-1]), dtype=np.float32)
    per_feature = np.broadcast_to(hidden_gradient[:, :, None, :], (*indices.shape, hidden_gradient.shape[-1]))
    np.add.at(result, inverse, per_feature.reshape(-1, hidden_gradient.shape[-1]))
    keep = used != padding
    return used[keep], result[keep]


class SparseAdam:
    """Lazy sparse updates with per-row clocks (including bias correction)."""
    def __init__(self, parameter):
        self.first = np.zeros_like(parameter)
        self.second = np.zeros_like(parameter)
        self.steps = np.zeros((len(parameter), 1) if parameter.ndim == 2 else (), dtype=np.int64)

    def update(self, parameter, gradient, rate, indices=None, decay=0.0):
        selected = slice(None) if indices is None else indices
        gradient = np.clip(gradient, -1, 1)
        self.first[selected] = .9 * self.first[selected] + .1 * gradient
        self.second[selected] = .999 * self.second[selected] + .001 * gradient * gradient
        if indices is None:
            self.steps += 1
            count = self.steps
        else:
            self.steps[indices] += 1
            count = self.steps[indices]
        estimate = self.first[selected] / (1 - .9 ** count)
        variance = self.second[selected] / (1 - .999 ** count)
        parameter[selected] -= rate * (estimate / (np.sqrt(variance) + 1e-8) + decay * parameter[selected])


def feature_coverage(training, validation, mirror=False):
    seen = np.zeros(FEATURES + 1, dtype=bool)
    for start in range(0, len(training), 4096):
        active = training[start:start + 4096]
        seen[active.ravel()] = True
        if mirror:
            seen[mirror_indices(active).ravel()] = True
    absent, total = 0, 0
    for start in range(0, len(validation), 4096):
        active = validation[start:start + 4096]
        valid = active != FEATURES
        absent += int((~seen[active] & valid).sum())
        total += int(valid.sum())
    return dict(training_unique_features=int(seen[:-1].sum()), feature_count=FEATURES,
                includes_possible_mirror_augmentation=mirror,
                validation_unseen_feature_fraction=absent / max(total, 1))


def export(path, weights, bias, output):
    hidden = len(bias)
    if hidden not in (32, 64, 128, 256, 512) or weights.shape != (FEATURES + 1, hidden) or output.shape != (hidden,):
        raise ValueError('Unsupported NNUE dimensions')
    wi = np.clip(np.rint(weights[:FEATURES] * SCALE), -4096, 4096).astype('<i2')
    bi = np.clip(np.rint(bias * SCALE), -1000000, 1000000).astype('<i4')
    oi = np.clip(np.rint(output * CP_SCALE * SCALE), -16384, 16384).astype('<i2')
    payload = bi.tobytes() + wi.tobytes() + oi.tobytes() + struct.pack('<i', 12)
    header = struct.pack('<8s7I', b'SHIDNN01', 1 if hidden == 32 else 2, FEATURES, hidden, SCALE * SCALE, 127,
                         len(payload), zlib.crc32(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(header + payload)
    temporary.replace(path)
    return wi, bi, oi


def train(args):
    artifacts = (args.output, args.output.with_suffix(args.output.suffix + '.json'),
                 args.output.with_name(args.output.name + '.tmp'))
    if any(p.exists() for p in artifacts[:2]) and not args.force:
        raise ValueError('Output or report exists; choose a new path or use --force')
    protected = ({(args.data / name).resolve() for name in ('manifest.json', 'train.bin', 'validation.bin')}
                 if args.data.is_dir() else {args.data.resolve()})
    if any(p.resolve() in protected for p in artifacts):
        raise ValueError('Output artifacts must differ from input data')
    if not 0 < args.validation_fraction < 1 or args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError('Invalid training hyperparameters')
    hidden = getattr(args, 'hidden', HIDDEN)
    if hidden not in (32, 64, 128, 256, 512):
        raise ValueError('Unsupported hidden width')
    factorized = getattr(args, 'factorized', True)
    piece_factors = factorized and getattr(args, 'piece_factors', True)
    mirror = getattr(args, 'mirror', True)
    loss_kind = getattr(args, 'loss', 'huber')
    huber_delta = getattr(args, 'huber_delta', 600.0)
    residual_lr = getattr(args, 'residual_lr', .1)
    decay = getattr(args, 'weight_decay', .01)
    patience = getattr(args, 'patience', 4)
    score_clip = getattr(args, 'score_clip', 3000)
    if not np.isfinite(score_clip) or not 300 <= score_clip <= 20000:
        raise ValueError('score_clip must be between 300 and 20000')
    if (not np.isfinite([huber_delta, residual_lr, decay]).all() or huber_delta <= 0
            or not 0 <= residual_lr <= 1 or decay < 0 or patience < 1):
        raise ValueError('Invalid loss/regularization settings')
    rng = np.random.default_rng(args.seed)
    sources = {str(path.resolve()): digest_file(path) for path in (
        Path(__file__), Path(__file__).with_name('nnue_data.py'))}
    prepared = args.data.is_dir()
    data_file = args.data / 'manifest.json' if prepared else args.data
    data_digest = digest_file(data_file)
    if prepared:
        x_train, y_train, x_val, y_val, dataset = open_prepared(args.data)
        score_clip = dataset.get('score_clip_cp', 3000)
        if mirror and not dataset.get('horizontal_mirror_deduplicated'):
            raise ValueError('Prepare the dataset again to exclude mirrored validation leakage, or use --no-mirror')
        split_report = {k: dataset[k] for k in ('training_game_count', 'validation_game_count')}
        split_report['dataset_manifest'] = dataset
    else:
        rows = load_data(args.data)
        groups = sorted({r['source_game'] for r in rows})
        if len(groups) < 2:
            raise ValueError('At least two source games are required for disjoint validation')
        rng.shuffle(groups)
        count = min(len(groups) - 1, max(1, round(len(groups) * args.validation_fraction)))
        val_groups = set(groups[:count])
        train_rows = [r for r in rows if r['source_game'] not in val_groups]
        val_rows = [r for r in rows if r['source_game'] in val_groups]
        x_train, y_train = dataset_arrays(train_rows, score_clip)
        x_val, y_val = dataset_arrays(val_rows, score_clip)
        split_report = dict(training_games=sorted(set(groups) - val_groups), validation_games=sorted(val_groups))
    weights = (np.zeros((FEATURES + 1, hidden), dtype=np.float32) if factorized else
               rng.normal(0, .025, (FEATURES + 1, hidden)).astype(np.float32))
    weights[-1] = 0
    shared = rng.normal(0, .025, (PER_KING + 1, hidden)).astype(np.float32) if factorized else None
    if shared is not None:
        shared[-1] = 0
    pieces = rng.normal(0, .01, (27, hidden)).astype(np.float32) if piece_factors else None
    if pieces is not None:
        pieces[-1] = 0
    bias = np.full(hidden, .5, dtype=np.float32)
    output = rng.normal(0, .04, hidden).astype(np.float32)
    optimizers = [SparseAdam(a) for a in (weights, bias, output)]
    shared_optimizer = SparseAdam(shared) if factorized else None
    piece_optimizer = SparseAdam(pieces) if piece_factors else None
    history, best_epoch, stalled = [], 0, 0

    def metrics(x, y, quantized=False):
        total = np.zeros(3, dtype=np.float64)
        for start in range(0, len(y), args.batch_size):
            target = y[start:start + args.batch_size]
            pred = forward(x[start:start + args.batch_size], weights, bias, output, shared, quantized, pieces)[0]
            total += (objective(pred, target, loss_kind, huber_delta)[0] * len(target),
                      np.square(pred - target).sum() * CP_SCALE ** 2,
                      np.abs(pred - target).sum() * CP_SCALE)
        return dict(zip(('loss', 'mse_cp', 'mae_cp'), (total / len(y)).tolist()))

    train_initial, val_initial, quant_initial = metrics(x_train, y_train), metrics(x_val, y_val), metrics(x_val, y_val, True)
    initial = dict(train_mse_cp=train_initial['mse_cp'], validation_mse_cp=val_initial['mse_cp'],
                   validation_loss=val_initial['loss'], quantized_validation=quant_initial)
    coverage = feature_coverage(x_train, x_val, mirror)
    print(json.dumps(dict(hidden=hidden, training_positions=len(y_train), validation_positions=len(y_val), initial=initial)), flush=True)
    best_loss = quant_initial['loss']
    best = (weights.copy(), bias.copy(), output.copy(), shared.copy() if factorized else None,
            pieces.copy() if piece_factors else None)
    for epoch in range(args.epochs):
        rate = args.learning_rate * (.1 + .9 * .5 * (1 + np.cos(np.pi * epoch / max(1, args.epochs - 1))))
        for selected in shuffled_batches(len(y_train), args.batch_size, rng, max(65536, args.batch_size)):
            x, target = x_train[selected], y_train[selected]
            if mirror:
                reflected = rng.random(len(x)) < .5
                x = x.copy()
                x[reflected] = mirror_indices(x[reflected])
            pred, pre, difference = forward(x, weights, bias, output, shared, pieces=pieces)
            _, derivative = objective(pred, target, loss_kind, huber_delta)
            output_gradient = difference.T @ derivative
            hidden_gradient = derivative[:, None, None] * output[None, None, :]
            hidden_gradient = np.broadcast_to(hidden_gradient, pre.shape).copy()
            hidden_gradient[:, 1] *= -1
            hidden_gradient *= (pre > 0) & (pre < 127 / SCALE)
            bias_gradient = hidden_gradient.sum(axis=(0, 1))
            used, weight_gradient = embedding_gradient(x, hidden_gradient, FEATURES)
            optimizers[0].update(weights, weight_gradient, rate * (residual_lr if factorized else 1), used, decay)
            optimizers[1].update(bias, bias_gradient, rate)
            optimizers[2].update(output, output_gradient, rate)
            if factorized:
                used, gradient = embedding_gradient(shared_indices(x), hidden_gradient, PER_KING)
                shared_optimizer.update(shared, gradient, rate * (.25 if piece_factors else 1), used)
            if piece_factors:
                used, gradient = embedding_gradient(piece_indices(x), hidden_gradient, 26)
                piece_optimizer.update(pieces, gradient, rate, used)
            output[:] = np.clip(output, -16384 / (CP_SCALE * SCALE), 16384 / (CP_SCALE * SCALE))
        train_metrics, val_metrics, quant_metrics = metrics(x_train, y_train), metrics(x_val, y_val), metrics(x_val, y_val, True)
        epoch_metrics = dict(epoch=epoch + 1, learning_rate=rate, train_mse_cp=train_metrics['mse_cp'],
                             validation_mse_cp=val_metrics['mse_cp'], validation_loss=val_metrics['loss'],
                             quantized_validation=quant_metrics)
        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics), flush=True)
        if quant_metrics['loss'] < best_loss:
            best_loss, best_epoch, stalled = quant_metrics['loss'], epoch + 1, 0
            best = (weights.copy(), bias.copy(), output.copy(), shared.copy() if factorized else None,
                    pieces.copy() if piece_factors else None)
        else:
            stalled += 1
            if stalled >= patience:
                break
    weights, bias, output, shared, pieces = best
    selected_metrics = metrics(x_val, y_val)
    if factorized:
        # Training-only shared features are folded into each king bucket. No
        # inference format, feature set or engine runtime cost changes.
        weights[:FEATURES].reshape(82, PER_KING, hidden)[:] += shared[None, :PER_KING]
        shared = None
    if piece_factors:
        weights[:FEATURES].reshape(82, PER_KING, hidden)[:] += pieces[piece_indices(np.arange(PER_KING))][None]
        pieces = None
    if digest_file(data_file) != data_digest or (prepared and any(
            digest_file(args.data / name) != digest for name, digest in dataset['files'].items())):
        raise RuntimeError('Teacher data changed during training')
    if any(digest_file(Path(path)) != digest for path, digest in sources.items()):
        raise RuntimeError('Trainer changed during training')
    wi, bi, oi = export(args.output, weights, bias, output)
    qweights = np.vstack((wi.astype(np.int32), np.zeros((1, hidden), np.int32)))
    quant_error = 0.0
    for start in range(0, len(y_val), args.batch_size):
        accum = qweights[x_val[start:start + args.batch_size]].sum(axis=2) + bi
        activation = np.clip(accum, 0, 127)
        score = np.trunc((activation[:, 0] - activation[:, 1]) @ oi.astype(np.int64) / 4096)
        quant_error += float(np.square(score - y_val[start:start + args.batch_size] * CP_SCALE).sum())
    report = dict(schema_version=1, architecture=f'shared king-conditioned {hidden}-unit CReLU difference',
                  hidden=hidden, epochs_requested=args.epochs, batch_size=args.batch_size,
                  learning_rate=args.learning_rate, shuffle='blocks of 65536 positions',
                  factorized=factorized, piece_factors=piece_factors, mirror_augmentation=mirror, loss=loss_kind,
                  huber_delta_cp=huber_delta, residual_learning_rate_multiplier=residual_lr,
                  residual_weight_decay=decay, optimizer='lazy sparse Adam with per-row bias correction',
                  learning_rate_schedule='cosine to 0.1 times initial rate', patience=patience,
                  selected_epoch=best_epoch, checkpoint_selection='quantized validation loss',
                  selected_validation_loss=best_loss, feature_coverage=coverage,
                  score_clip_cp=score_clip,
                  source_sha256=sources, numpy_version=np.__version__,
                  seed=args.seed, data_sha256=data_digest,
                  model_sha256=digest_file(args.output),
                  training_positions=len(y_train), validation_positions=len(y_val), **split_report,
                  position_deduplicated=True, initial=initial, epochs=history,
                  selected_validation_mse_cp=selected_metrics['mse_cp'], quantized_validation_mse_cp=quant_error / len(y_val),
                  limitations=['Teacher-score fit only; no playing-strength or Elo claim',
                               'Small self-generated data is a pipeline smoke test, not a production net',
                               'Validation selects the checkpoint; use a separate test set and paired matches for final acceptance'])
    args.output.with_suffix(args.output.suffix + '.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--hidden', type=int, choices=(32, 64, 128, 256, 512), default=32)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=.003)
    parser.add_argument('--factorized', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--piece-factors', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--mirror', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--loss', choices=('mse', 'huber', 'sigmoid'), default='huber')
    parser.add_argument('--huber-delta', type=float, default=600, help='Huber transition in CP')
    parser.add_argument('--residual-lr', type=float, default=.1, help='King-specific learning rate multiplier')
    parser.add_argument('--weight-decay', type=float, default=.01, help='Sparse king-specific weight decay')
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--score-clip', type=float, default=3000, help='CP clipping for direct JSONL; prepared data retains its own threshold')
    parser.add_argument('--validation-fraction', type=float, default=.2)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--force', action='store_true')
    train(parser.parse_args())
