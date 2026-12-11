#!/usr/bin/env python3
"""詰み探索のベンチマーク。src/usi_bench.cpp の bench tsume と同じ局面を go tsume で計測する。

Usage: python3 bench/bench_tsume.py build/shidare [--baseline OLD_ENGINE] [--repeat N]

各局面について status / move / plies / nodes / 時間を Markdown の表で出力する。
--baseline を指定すると旧エンジンも同じ局面で計測し、時間の比（旧 / 新）を併記する。
--corpus DIR では留保問題を各手数から取り、go mate と go tsume の返答を個別に照合する。
こちらのモードは新旧に同じ --threads と1題あたり --ms を使用する。
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from shidare_tools.cli import positive
from shidare_tools.engines import Engine
from shidare_tools.files import digest_file, write_json
from shidare_tools.tsume_corpus import corpus, sample_by_length

# (名前, SFEN, 手順, attack/defense, 深さ)
CASES = [
    ('mate5-1', '9/9/6R1+R/5k3/9/7+S1/9/9/9 b 2b4g3s4n4l18p 1', '', 'attack', 5),
    ('mate5-2', '9/9/9/R8/9/9/1k2+S4/9/3+N5 b RG2b3g3s3n4l18p 1', '', 'attack', 5),
    ('mate5-3', '9/9/9/9/9/9/7+S1/5G2k/9 b RSr2b3g2s4n4l18p 1', '', 'attack', 5),
    ('mate5-4', '5k3/9/9/3+P1B1N1/9/9/9/9/9 b RSrb4g3s3n4l17p 1', '', 'attack', 5),
    ('mate5-5', '1l7/k8/9/G8/3+R5/9/9/9/9 b R2b3g4s4n3l18p 1', '', 'attack', 5),
    ('defense6', '5k3/9/9/3+P1B1N1/9/9/9/9/9 b RSrb4g3s3n4l17p 1', 'S*4b', 'defense', 6),
    ('nomate3', '9/9/9/9/9/2k6/4r4/9/9 b RBSLb4g3s4n3l18p 1', '', 'attack', 3),
    ('nomate5', '9/9/9/9/9/2k6/4r4/9/9 b RBSLb4g3s4n3l18p 1', '', 'attack', 5),
]


class TsumeEngine(Engine):
    label = 'Benchmark engine'

    def __init__(self, executable, threads=1, learned_order=False):
        options = {'USI_OwnBook': 'false', 'TsumeMode': 'true', 'Threads': threads}
        if learned_order:
            options['UseLearnedTsumeOrder'] = 'true'
        super().__init__(executable, overrides=options)

    def line(self, prefix, timeout=900):
        return self.until(prefix, timeout=timeout)[-1].strip()

    def tsume(self, sfen, moves, side, depth, repeat):
        self.send('position sfen ' + sfen + (' moves ' + moves if moves else ''))
        best = None
        for _ in range(repeat):
            start = time.perf_counter()
            self.send(f'go tsume {side} depth {depth} movetime 600000')
            fields = self.line('tsume ').split()
            elapsed = time.perf_counter() - start
            result = dict(zip(fields[2::2], fields[3::2]))
            result['status'] = fields[1]
            result['seconds'] = elapsed
            if best is None or elapsed < best['seconds']:
                best = result
        return best

    def perft(self, depth):
        self.send('position startpos')
        self.send(f'perft depth {depth}')
        fields = self.line('info string perft').split()
        stats = dict(zip(fields[3::2], fields[4::2]))
        return int(stats['nodes']), int(stats['time']) / 1000.0

    def bench(self, nodes):
        self.send(f'bench nodes {nodes}')
        fields = self.line('info string bench total').split()
        stats = dict(zip(fields[4::2], fields[5::2]))
        return int(stats['nodes']), int(stats['time']) / 1000.0


def replay(engine, sfen, pv):
    """Check each move against legal perft root moves, including all checks and the final mate."""
    engine.send('setoption name TsumeMode value true')
    for ply, move in enumerate(pv):
        engine.send('position sfen ' + sfen + (' moves ' + ' '.join(pv[:ply]) if ply else ''))
        engine.send('perft depth 1 divide')
        lines = engine.until('info string perft depth 1 ')
        entry = next((line.split() for line in lines if line.startswith(move + ': ')), None)
        stats = dict(zip(entry[2::2], entry[3::2])) if entry else {}
        if not stats or (ply % 2 == 0 and stats['checks'] != '1') or (
                ply == len(pv) - 1 and stats['mates'] != '1'):
            raise ValueError(f'Illegal move or incorrect mate at ply {ply + 1}: {sfen} {pv}')


def measure(engine, mode, sfen, solution, ms):
    # go mate accepts one-king positions with the default TsumeMode=false.
    engine.send('setoption name TsumeMode value ' + ('false' if mode == 'mate' else 'true'))
    engine.send('position sfen ' + sfen)
    command = f'go mate {ms}' if mode == 'mate' else f'go tsume attack depth {len(solution)} movetime {ms}'
    prefix = 'checkmate ' if mode == 'mate' else 'tsume '
    start = time.perf_counter()
    engine.send(command)
    reply = engine.line(prefix, timeout=ms / 1000 + 5).split()[1:]
    elapsed = time.perf_counter() - start
    if mode == 'mate':
        timeout = reply == ['timeout']
        result = dict(status='timeout' if timeout else 'mate', pv=[] if timeout else reply)
        if not timeout and (len(reply) != len(solution) or reply[0] != solution[0]):
            raise ValueError(f'Wrong go mate answer: {sfen}, {reply}')
    else:
        fields = dict(zip(reply[1::2], reply[2::2]))
        result = dict(status=reply[0], move=fields['move'], plies=int(fields['plies']), nodes=int(fields['nodes']))
        if result['status'] not in ('mate', 'timeout') or (result['status'] == 'mate' and
                (result['move'] != solution[0] or result['plies'] != len(solution))):
            raise ValueError(f'Wrong iterative answer: {sfen}, {reply}')
    return dict(result, seconds=elapsed)


def bench_corpus(args):
    _, test = corpus(args.corpus)
    roots = sample_by_length(test, args.per_ply)
    paths = {'candidate': args.engine}
    if args.baseline:
        paths['baseline'] = args.baseline
    rows = []
    with ExitStack() as stack:
        engines = {}
        for role, path in paths.items():
            use_order = role == 'candidate' and args.learned_order
            engines[role] = stack.enter_context(TsumeEngine(path, args.threads, use_order))
        for index, line in enumerate(roots):
            sfen, moves = line.split(' moves ')
            solution = moves.split()
            row = {'sfen': sfen, 'plies': len(solution), 'solution': solution}
            verify = {tuple(solution)}
            for role in (list(engines) if index % 2 == 0 else reversed(engines)):
                row[role] = {}
                for mode in ['mate', 'tsume']:
                    result = measure(engines[role], mode, sfen, solution, args.ms)
                    row[role][mode] = result
                    if result.get('pv'):
                        verify.add(tuple(result['pv']))
            # go tsume returns the root move only. Check it against the replayed corpus solution.
            for pv in verify:
                replay(engines.get('baseline', engines['candidate']), sfen, pv)
            rows.append(row)
    for role in paths:
        for mode in ['mate', 'tsume']:
            outcomes = Counter(row[role][mode]['status'] for row in rows)
            print(f'{role} go {mode}, Threads={args.threads}, {args.ms}ms, {dict(outcomes)}', flush=True)
    if args.json:
        write_json(args.json, {'threads': args.threads, 'ms': args.ms, 'per_ply': args.per_ply,
                               'candidate_learned_order': args.learned_order,
                               'binaries': {k: digest_file(p) for k, p in paths.items()}, 'positions': rows})


def fmt_ms(seconds):
    return f'{seconds * 1000:.1f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--repeat', type=int, default=3, help='各局面の計測回数（最良値を採用）')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--baseline-threads', type=int, default=1)
    parser.add_argument('--corpus', type=Path, help='3〜51手の問題集。学習と同じ規則で留保した問題を使う')
    parser.add_argument('--learned-order', action='store_true', help='問題集の候補側だけで学習済み王手順序を有効にする')
    parser.add_argument('--per-ply', type=positive, default=3)
    parser.add_argument('--ms', type=positive, default=200, help='問題集の各探索に与えるミリ秒')
    parser.add_argument('--json', type=Path, help='問題集ベンチマークの局面別結果')
    args = parser.parse_args()
    if args.corpus:
        return bench_corpus(args)
    if args.learned_order:
        parser.error('--learned-order requires --corpus')

    engine = TsumeEngine(args.engine, args.threads)
    baseline = TsumeEngine(args.baseline, args.baseline_threads) if args.baseline else None

    if baseline:
        print('| 局面 | 深さ | 結果 | 旧 nodes | 旧 時間(ms) | 新 nodes | 新 時間(ms) | 倍率 |')
        print('|---|---|---|---|---|---|---|---|')
    else:
        print('| 局面 | 深さ | 結果 | nodes | 時間(ms) |')
        print('|---|---|---|---|---|')
    for name, sfen, moves, side, depth in CASES:
        new = engine.tsume(sfen, moves, side, depth, args.repeat)
        summary = f"{new['status']} {new['move']} plies {new['plies']}"
        if baseline:
            old = baseline.tsume(sfen, moves, side, depth, args.repeat)
            if old['status'] != new['status'] or old['plies'] != new['plies']:
                summary += f" (旧: {old['status']} {old['move']} plies {old['plies']})"
            elif old['move'] != new['move']:
                summary += f" (旧 move: {old['move']})"
            ratio = old['seconds'] / new['seconds'] if new['seconds'] > 0 else float('inf')
            print(f"| {name} | {depth} | {summary} | {old['nodes']} | {fmt_ms(old['seconds'])} "
                  f"| {new['nodes']} | {fmt_ms(new['seconds'])} | {ratio:.1f}x |")
        else:
            print(f"| {name} | {depth} | {summary} | {new['nodes']} | {fmt_ms(new['seconds'])} |")

    print()
    print('| 計測 | 旧 | 新 |' if baseline else '| 計測 | 結果 |')
    print('|---|---|---|' if baseline else '|---|---|')
    perft_nodes, perft_seconds = engine.perft(4)
    bench_nodes, bench_seconds = engine.bench(200000)
    if baseline:
        old_perft_nodes, old_perft_seconds = baseline.perft(4)
        old_bench_nodes, old_bench_seconds = baseline.bench(200000)
        print(f'| perft depth 4 | {old_perft_nodes} nodes, {fmt_ms(old_perft_seconds)} ms '
              f'| {perft_nodes} nodes, {fmt_ms(perft_seconds)} ms |')
        print(f'| bench nodes 200000 | {old_bench_nodes} nodes, {fmt_ms(old_bench_seconds)} ms '
              f'| {bench_nodes} nodes, {fmt_ms(bench_seconds)} ms |')
        baseline.close()
    else:
        print(f'| perft depth 4 | {perft_nodes} nodes, {fmt_ms(perft_seconds)} ms |')
        print(f'| bench nodes 200000 | {bench_nodes} nodes, {fmt_ms(bench_seconds)} ms |')
    engine.close()


if __name__ == '__main__':
    main()
