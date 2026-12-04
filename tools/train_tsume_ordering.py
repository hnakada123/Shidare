#!/usr/bin/env python3
"""Fit integer checking-move priorities or benchmark df-pn on held-out problems.

Build shidare_tsume_corpus, then pass its path and the ShogiBoardQ tsumeshogi
directory. Only top-level collections are used. Both commands use the same split.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import subprocess
import tempfile

from shidare_tools.files import atomic_write


def lineage(line):
    """Last eight plies before mate, relative to the final king, modulo reflection.

    This is the family definition used by ShogiBoardQ's retrograde generator.
    Moving a composition or extending its opening keeps the family together.
    """
    sfen, pv = line.split(" moves ")
    board, turn, _, _ = sfen.split()
    defender = "k" if turn == "b" else "K"
    for rank, row in enumerate(board.split("/")):
        file = 9
        for piece in row:
            if piece == defender:
                king = f"{file}{chr(97 + rank)}"
                break
            if piece != "+":
                file -= int(piece) if piece.isdigit() else 1
        else:
            continue
        break
    else:
        raise ValueError(f"Missing defending king: {sfen}")
    moves = pv.split()
    for move in moves:
        if move[:2] == king:
            king = move[2:4]
    origin_x, origin_y = int(king[0]), ord(king[1])

    def relative(sq, sign):
        return (sign * (int(sq[0]) - origin_x),
                (ord(sq[1]) - origin_y) * (1 if turn == "b" else -1))

    return min(tuple(
        ("drop", move[0], *relative(move[2:4], sign)) if move[1] == "*" else
        ("move", *relative(move[:2], sign), *relative(move[2:4], sign), move.endswith("+"))
        for move in moves[-9:-1]) for sign in (1, -1))


def corpus(directory):
    train, test = [], []
    families = {}
    positions = set()
    for path in sorted(directory.glob("tsume_*ply_*.txt")):
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sfen, pv = line.split(" moves ")
            key = " ".join(sfen.split()[:3])
            if key in positions:
                raise ValueError(f"duplicate root: {sfen}")
            positions.add(key)
            if len(pv.split()) != int(path.name.split("_")[1][:-3]):
                raise ValueError(f"PV length does not match {path.name}: {sfen}")
            family = lineage(line)
            if family not in families:
                digest = hashlib.sha256(repr(family).encode("ascii")).digest()
                families[family] = digest[0] < 51  # ~20% of families
            (test if families[family] else train).append(line)
    if not train or not test:
        raise ValueError("expected both training and held-out problems")
    print(f"problems train={len(train)} heldout={len(test)} "
          f"families train={len(families)-sum(families.values())} heldout={sum(families.values())}",
          flush=True)
    return train, test


def native_output(binary, arguments, lines):
    with tempfile.TemporaryFile("w+") as source, tempfile.TemporaryFile("w+") as output:
        for line in lines:
            print(line, file=source)
        source.seek(0)
        subprocess.run([str(binary.resolve()), *arguments], stdin=source, stdout=output, check=True)
        output.seek(0)
        yield from output


def fit(args, train, test):
    import numpy as np
    from array import array

    def examples(lines, excluded):
        seen = set()
        starts = []
        correct = []
        packed = array("I")
        for record in native_output(args.binary, ["extract"], lines):
            key, best, *features = map(int, record.split())
            if key in excluded or key in seen:
                continue
            seen.add(key)
            if best < 0:
                continue
            starts.append(len(packed))
            correct.append(len(packed) + best)
            packed.extend(features)
        if not starts:
            raise ValueError("no positions with competing checking moves in split")
        encoded = np.asarray(packed, dtype=np.uint32)
        indices = ((encoded[:, None] >> np.array([24, 16, 8, 0], np.uint32)) & 255).astype(np.uint8)
        return (indices, np.array(starts), np.array(correct)), seen

    heldout, heldout_keys = examples(test, set())
    training, _ = examples(train, heldout_keys)
    feats, starts, correct = training
    # Conditional softmax: each position contributes one target regardless of its
    # number of legal checks. Optimise the shared feature weights with Adam.
    n = int(max(feats.max(), heldout[0].max())) + 1
    weights, momentum, velocity = np.zeros(n), np.zeros(n), np.zeros(n)
    sizes = np.diff(np.append(starts, len(feats)))
    flat = feats.ravel()
    targets = np.bincount(feats[correct].ravel(), minlength=n)
    for step in range(1, 101):
        scores = np.exp(weights[feats].sum(axis=1))
        probs = scores / np.repeat(np.add.reduceat(scores, starts), sizes)
        gradient = (np.bincount(flat, weights=np.repeat(probs, feats.shape[1]), minlength=n)
                    - targets) / len(starts) + 0.001 * weights
        momentum = 0.9 * momentum + 0.1 * gradient
        velocity = 0.999 * velocity + 0.001 * gradient**2
        weights -= 0.08 * (momentum / (1 - 0.9**step)) / (np.sqrt(velocity / (1 - 0.999**step)) + 1e-8)

    quantized = np.rint(weights * 64).astype(int)
    for name, (x, begin, expected) in (("train", training), ("heldout", heldout)):
        score = quantized[x].sum(axis=1)
        longest = np.maximum.reduceat(score, begin)
        # First occurrence among maximisers, matching the engine's tie policy.
        selected = np.minimum.reduceat(np.where(
            score == np.repeat(longest, np.diff(np.append(begin, len(score)))),
            np.arange(len(score)), len(score)), begin)
        print(f"{name} positions={len(begin)} baseline_top1={np.mean(expected == begin):.4f} "
              f"learned_top1={np.mean(expected == selected):.4f}", flush=True)
    lines = ["// Generated by tools/train_tsume_ordering.py fit"]
    for i in range(0, len(quantized), 12):
        lines.append("    " + ", ".join(map(str, quantized[i:i + 12])) + ",")
    atomic_write(args.output, ("\n".join(lines) + "\n").encode("ascii"))


def sample_by_length(lines, per_ply):
    """Return a stable sample shared by the native and USI benchmarks."""
    by_length = defaultdict(list)
    for line in lines:
        by_length[len(line.split(" moves ")[1].split())].append(line)
    sample = []
    for length in sorted(by_length):
        ordered = sorted(by_length[length], key=lambda s: hashlib.sha256(s.encode()).digest())
        sample.extend(ordered[:per_ply])
    return sample


def benchmark(args, test):
    sample = sample_by_length(test, args.per_ply)
    binaries = ([args.baseline] if args.baseline else []) + [args.binary]
    runs = [[] for _ in binaries]
    # Alternate which executable runs first in each paired block. This keeps CPU
    # load and frequency changes from being confounded with the engine version.
    block_size = 16
    for start in range(0, len(sample), block_size):
        block = sample[start:start + block_size]
        order = list(range(len(binaries)))
        if (start // block_size) % 2:
            order.reverse()
        for i in order:
            options = ["bench", str(args.ms)]
            if args.learned_order and i == len(binaries) - 1:
                options.append("--learned-order")
            for output in native_output(binaries[i], options, block):
                status, nodes, seconds = output.split()
                runs[i].append((status, int(nodes), float(seconds)))
    for binary, results in zip(binaries, runs):
        if len(results) != len(sample):
            raise ValueError(f"missing results from {binary}")
        counts = Counter(row[0] for row in results)
        print(f"{binary} roots={len(sample)} statuses={dict(counts)} "
              f"seconds={sum(row[2] for row in results):.3f}", flush=True)
        within = sum(status == "solved" and nodes <= args.node_threshold
                     for status, nodes, _ in results)
        censored = sum(status != "solved" and nodes < args.node_threshold
                       for status, nodes, _ in results)
        print(f"solved within {args.node_threshold} nodes={within} "
              f"unresolved below threshold={censored}", flush=True)
        if counts["wrong"]:
            i = next(i for i, row in enumerate(results) if row[0] == "wrong")
            raise ValueError(f"incorrect result: {sample[i]}")
    if len(runs) == 2:
        paired = [pair for pair in zip(*runs) if all(row[0] == "solved" for row in pair)]
        print(f"jointly solved={len(paired)} " + " ".join(
            f"{name}_nodes={sum(pair[i][1] for pair in paired)} "
            f"{name}_seconds={sum(pair[i][2] for pair in paired):.3f}"
            for i, name in enumerate(("baseline", "candidate"))))
    if args.csv:
        import csv
        with args.csv.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["sfen", "plies", "engine", "status", "nodes", "seconds"])
            for name, rows in zip(["baseline", "candidate"][-len(runs):], runs):
                for line, row in zip(sample, rows):
                    sfen, pv = line.split(" moves ")
                    out.writerow([sfen, len(pv.split()), name, *row])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("fit", "bench"):
        cmd = sub.add_parser(command)
        cmd.add_argument("directory", type=Path)
        cmd.add_argument("binary", type=Path, help="shidare_tsume_corpus executable")
        if command == "fit":
            cmd.add_argument("output", type=Path, help="generated C++ coefficient initializer")
        else:
            cmd.add_argument("--baseline", type=Path, help="baseline executable, always uses default order")
            cmd.add_argument("--learned-order", action="store_true",
                             help="enable learned ordering for the candidate executable")
            cmd.add_argument("--ms", type=int, default=200)
            cmd.add_argument("--per-ply", type=int, default=10)
            cmd.add_argument("--node-threshold", type=int, default=10_000,
                             help="also count exact lines obtained within this many visited nodes")
            cmd.add_argument("--csv", type=Path)
    args = p.parse_args()
    train, test = corpus(args.directory)
    if args.command == "fit":
        fit(args, train, test)
    else:
        if min(args.ms, args.per_ply, args.node_threshold) < 1:
            p.error("--ms, --per-ply and --node-threshold must be positive")
        benchmark(args, test)


if __name__ == "__main__":
    main()
