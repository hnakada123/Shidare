#!/usr/bin/env python3
"""Train Shidare's quantized 32-unit king-conditioned NNUE on a CPU (NumPy).

Input JSONL: {"sfen": "...", "score_cp": 123, "source_game": "game-id"}.
Scores are ALWAYS Black's perspective, with a pawn near 100. No default model
is installed: validation loss is not a playing-strength measurement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np

HIDDEN = 32
PER_KING = 26 * 81 + 76
FEATURES = 82 * PER_KING
HAND_LIMITS = (18, 4, 4, 4, 4, 2, 2)
HAND_OFFSETS = (0, 18, 22, 26, 30, 34, 36)
PIECES = 'PLNSGBRK'
PROMOTED = {'P': 7, 'L': 8, 'N': 9, 'S': 10, 'B': 11, 'R': 12}
SCALE = 64
CP_SCALE = 600.0


def features(sfen):
    fields = sfen.split()
    if len(fields) != 4 or fields[1] not in ('b', 'w'):
        raise ValueError('Invalid SFEN fields')
    rows = fields[0].split('/')
    if len(rows) != 9:
        raise ValueError('Invalid SFEN rank count')
    board, kings = [], [None, None]
    for row, text in enumerate(rows):
        col, promoted = 0, False
        for char in text:
            if char == '+':
                if promoted:
                    raise ValueError('Repeated promotion marker')
                promoted = True
                continue
            if char.isdigit():
                if promoted or char == '0':
                    raise ValueError('Invalid SFEN empty squares')
                col += int(char)
                continue
            kind = char.upper()
            if kind not in PIECES or col >= 9:
                raise ValueError('Invalid SFEN board piece')
            side, square = int(char.islower()), row * 9 + col
            if kind == 'K':
                if promoted or kings[side] is not None:
                    raise ValueError('Invalid SFEN king')
                kings[side] = square
            else:
                if promoted and kind not in PROMOTED:
                    raise ValueError('Invalid promotion')
                board.append((side, PROMOTED[kind] if promoted else PIECES.index(kind), square))
            col += 1
            promoted = False
        if col != 9 or promoted:
            raise ValueError('Invalid SFEN rank width')
    hands = [[0] * 7 for _ in range(2)]
    count = ''
    if fields[2] != '-':
        for char in fields[2]:
            if char.isdigit():
                count += char
                continue
            if char.upper() not in PIECES[:7]:
                raise ValueError('Invalid SFEN hand piece')
            side, kind = int(char.islower()), PIECES.index(char.upper())
            if hands[side][kind]:
                raise ValueError('Repeated hand piece')
            hands[side][kind] = int(count) if count else 1
            if not 1 <= hands[side][kind] <= HAND_LIMITS[kind]:
                raise ValueError('Invalid hand count')
            count = ''
        if count:
            raise ValueError('Trailing hand count')
    result = []
    for perspective in (0, 1):
        king = kings[perspective]
        anchor = 81 if king is None else (king if perspective == 0 else 80 - king)
        base = anchor * PER_KING
        active = [base + ((int(side != perspective) * 13 + kind) * 81) +
                  (square if perspective == 0 else 80 - square)
                  for side, kind, square in board]
        for side in (0, 1):
            for kind, n in enumerate(hands[side]):
                active.extend(base + 26 * 81 + int(side != perspective) * 38 + HAND_OFFSETS[kind] + slot
                              for slot in range(n))
        result.append(active)
    return result


def load_data(path):
    rows, seen = [], set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = ' '.join(row['sfen'].split()[:3])
        score = float(row['score_cp'])
        if not np.isfinite(score) or abs(score) >= 29000:
            raise ValueError(f'Line {number}: nonfinite or decisive score cannot be a CP target')
        if not str(row.get('source_game', '')):
            raise ValueError(f'Line {number}: source_game is required for disjoint validation')
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(row, source_game=str(row['source_game']), features=features(row['sfen']), score_cp=score))
    if not rows:
        raise ValueError('No training positions')
    return rows


def dataset_arrays(rows):
    width = max(len(f) for row in rows for f in row['features'])
    indices = np.full((len(rows), 2, width), FEATURES, dtype=np.int32)
    for i, row in enumerate(rows):
        for side in (0, 1):
            indices[i, side, :len(row['features'][side])] = row['features'][side]
    tempo = np.array([12 if r['sfen'].split()[1] == 'b' else -12 for r in rows], dtype=np.float32)
    targets = (np.clip([r['score_cp'] for r in rows], -3000, 3000) - tempo) / CP_SCALE
    return indices, targets.astype(np.float32)


def forward(indices, weights, bias, output):
    pre = weights[indices].sum(axis=2) + bias
    active = np.clip(pre, 0, 127 / SCALE)
    difference = active[:, 0] - active[:, 1]
    return difference @ output, pre, difference


def export(path, weights, bias, output):
    wi = np.clip(np.rint(weights[:FEATURES] * SCALE), -4096, 4096).astype('<i2')
    bi = np.clip(np.rint(bias * SCALE), -1000000, 1000000).astype('<i4')
    oi = np.clip(np.rint(output * CP_SCALE * SCALE), -16384, 16384).astype('<i2')
    payload = bi.tobytes() + wi.tobytes() + oi.tobytes() + struct.pack('<i', 12)
    header = struct.pack('<8s7I', b'SHIDNN01', 1, FEATURES, HIDDEN, SCALE * SCALE, 127,
                         len(payload), zlib.crc32(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(header + payload)
    temporary.replace(path)
    return wi, bi, oi


def train(args):
    if args.output.exists() and not args.force:
        raise ValueError('Output exists; choose a new path or use --force')
    if not 0 < args.validation_fraction < 1 or args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError('Invalid training hyperparameters')
    data_digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    rows = load_data(args.data)
    rng = np.random.default_rng(args.seed)
    groups = sorted({r['source_game'] for r in rows})
    if len(groups) < 2:
        raise ValueError('At least two source games are required for disjoint validation')
    rng.shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * args.validation_fraction)))
    val_groups = set(groups[:count])
    train_rows = [r for r in rows if r['source_game'] not in val_groups]
    val_rows = [r for r in rows if r['source_game'] in val_groups]
    x_train, y_train = dataset_arrays(train_rows)
    x_val, y_val = dataset_arrays(val_rows)
    weights = rng.normal(0, .025, (FEATURES + 1, HIDDEN)).astype(np.float32)
    weights[-1] = 0
    bias = np.full(HIDDEN, .5, dtype=np.float32)
    output = rng.normal(0, .04, HIDDEN).astype(np.float32)
    first = [np.zeros_like(a) for a in (weights, bias, output)]
    second = [np.zeros_like(a) for a in (weights, bias, output)]
    step, history, best = 0, [], None

    def loss(x, y):
        total = 0.0
        for start in range(0, len(y), args.batch_size):
            pred = forward(x[start:start + args.batch_size], weights, bias, output)[0]
            total += float(np.square(pred - y[start:start + args.batch_size]).sum())
        return total / len(y) * CP_SCALE * CP_SCALE

    initial = dict(train_mse_cp=loss(x_train, y_train), validation_mse_cp=loss(x_val, y_val))
    best_loss = initial['validation_mse_cp']
    best = (weights.copy(), bias.copy(), output.copy())
    for epoch in range(args.epochs):
        order = rng.permutation(len(y_train))
        for start in range(0, len(order), args.batch_size):
            selected = order[start:start + args.batch_size]
            x, target = x_train[selected], y_train[selected]
            pred, pre, difference = forward(x, weights, bias, output)
            derivative = (2.0 / len(selected)) * (pred - target)
            output_gradient = difference.T @ derivative
            hidden_gradient = derivative[:, None, None] * output[None, None, :]
            hidden_gradient = np.broadcast_to(hidden_gradient, pre.shape).copy()
            hidden_gradient[:, 1] *= -1
            hidden_gradient *= (pre > 0) & (pre < 127 / SCALE)
            bias_gradient = hidden_gradient.sum(axis=(0, 1))
            flat = x.ravel()
            used, inverse = np.unique(flat, return_inverse=True)
            weight_gradient = np.zeros((len(used), HIDDEN), dtype=np.float32)
            per_feature = np.broadcast_to(hidden_gradient[:, :, None, :], (*x.shape, HIDDEN)).reshape(-1, HIDDEN)
            np.add.at(weight_gradient, inverse, per_feature)
            keep = used != FEATURES
            used, weight_gradient = used[keep], weight_gradient[keep]
            step += 1
            # Sparse Adam updates only active embeddings; untouched king buckets
            # remain unchanged. Dense moments are bounded (~70 MB total model state).
            for number, (parameter, gradient, indices) in enumerate(((weights, weight_gradient, used),
                                                                   (bias, bias_gradient, slice(None)),
                                                                   (output, output_gradient, slice(None)))):
                gradient = np.clip(gradient, -1, 1)
                first[number][indices] = .9 * first[number][indices] + .1 * gradient
                second[number][indices] = .999 * second[number][indices] + .001 * gradient * gradient
                estimate = first[number][indices] / (1 - .9 ** step)
                variance = second[number][indices] / (1 - .999 ** step)
                parameter[indices] -= args.learning_rate * estimate / (np.sqrt(variance) + 1e-8)
            output[:] = np.clip(output, -16384 / (CP_SCALE * SCALE), 16384 / (CP_SCALE * SCALE))
        metrics = dict(epoch=epoch + 1, train_mse_cp=loss(x_train, y_train), validation_mse_cp=loss(x_val, y_val))
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if metrics['validation_mse_cp'] < best_loss:
            best_loss = metrics['validation_mse_cp']
            best = (weights.copy(), bias.copy(), output.copy())
    weights, bias, output = best
    if hashlib.sha256(args.data.read_bytes()).hexdigest() != data_digest:
        raise RuntimeError('Teacher data changed during training')
    wi, bi, oi = export(args.output, weights, bias, output)
    qweights = np.vstack((wi.astype(np.int32), np.zeros((1, HIDDEN), np.int32)))
    quant_errors = []
    for start in range(0, len(y_val), args.batch_size):
        accum = qweights[x_val[start:start + args.batch_size]].sum(axis=2) + bi
        activation = np.clip(accum, 0, 127)
        score = np.trunc((activation[:, 0] - activation[:, 1]) @ oi.astype(np.int64) / 4096)
        quant_errors.extend(np.square(score - y_val[start:start + args.batch_size] * CP_SCALE).tolist())
    report = dict(schema_version=1, architecture='shared king-conditioned 32-unit CReLU difference',
                  seed=args.seed, data_sha256=data_digest,
                  model_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                  training_positions=len(train_rows), validation_positions=len(val_rows),
                  training_games=sorted(set(groups) - val_groups), validation_games=sorted(val_groups),
                  position_deduplicated=True, initial=initial, epochs=history,
                  selected_validation_mse_cp=best_loss, quantized_validation_mse_cp=float(np.mean(quant_errors)),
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
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=.003)
    parser.add_argument('--validation-fraction', type=float, default=.2)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--force', action='store_true')
    train(parser.parse_args())
