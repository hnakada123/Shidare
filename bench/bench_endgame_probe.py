#!/usr/bin/env python3
"""通常対局の詰み終局の7手前で、同じNNUE・ノード数で7手詰の事前確認の有無を比較する。"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from shidare_tools.cli import positive
from shidare_tools.engines import Referee, SearchPlayer
from shidare_tools.files import digest_file, read_json, write_json
from shidare_tools.usi import exact_infos, key, position_command, principal


def positions(directories, referee):
    for directory in directories:
        files = sorted((directory / 'games').glob('*.json'))
        if not files:
            raise ValueError(f'No match games in {directory}')
        for path in files:
            game = read_json(path)
            moves = game['moves']
            if game['terminal_reason'] == 'checkmate' and len(moves) >= 7:
                prefix = moves[:-7]
                state = referee.state(position_command(prefix))
                yield path, prefix, state['sfen']


def search(engine, referee, moves, nodes):
    # 診断用枝刈り設定の再適用で置換表・探索履歴を同時に消す。
    engine.send('setoption name UseNullMove value true')
    result = engine.go(position_command(moves), f'go nodes {nodes}', 120)
    if result['failure']:
        raise RuntimeError(result['failure'])
    info = principal(result['lines'])
    mate = info.score.value if info and info.score.kind == 'mate' else None
    full_line = bool(mate and mate > 0 and len(info.pv) == mate and
                     referee.state(position_command([*moves, *info.pv]))['reason'] == 'checkmate')
    # 事前確認が証明を返したときは、反復深化に入る前に深さ7のinfoが1件出る。
    root_proof = (mate == 7 and info.depth == 7 and len(list(exact_infos(result['lines']))) == 1)
    if root_proof and not full_line:
        raise ValueError(f'Incomplete root mate proof: {info}')
    return dict(move=result['move'], mate=mate, pv=list(info.pv) if info else [],
                info_nodes=info.nodes if info else None, terminal_pv=full_line, root_proof=root_proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--referee', type=Path, required=True)
    parser.add_argument('--eval-file', type=Path, required=True)
    parser.add_argument('--matches', type=Path, nargs='+', required=True, help='match_search.py 出力ディレクトリ')
    parser.add_argument('--exclude-matches', type=Path, nargs='+', default=[])
    parser.add_argument('--nodes', type=positive, default=16384)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ExitStack() as stack:
        referee = stack.enter_context(Referee([str(args.referee.resolve())]))
        engines = {}
        for name, value in [('off', 'false'), ('on', 'true')]:
            options = {'EvalFile': str(args.eval_file.resolve()), 'UseEndgameMateProbe': value}
            engines[name] = stack.enter_context(SearchPlayer(args.engine, 1, 8, options))
        seen = {key(sfen) for _, _, sfen in positions(args.exclude_matches, referee)}
        rows = []
        for path, moves, sfen in positions(args.matches, referee):
            if key(sfen) in seen:
                continue
            seen.add(key(sfen))
            rows.append({'game': str(path), 'sfen': sfen, **{
                name: search(engine, referee, moves, args.nodes) for name, engine in engines.items()}})
    if not rows:
        raise ValueError('No distinct positions seven plies before checkmate')
    summary = {name: {'mate_scores': sum((r[name]['mate'] or 0) > 0 for r in rows),
                      'terminal_pvs': sum(r[name]['terminal_pv'] for r in rows),
                      'root_proofs': sum(r[name]['root_proof'] for r in rows)}
               for name in engines}
    write_json(args.output, {'nodes': args.nodes, 'positions': len(rows), 'summary': summary,
                             'engine_sha256': digest_file(args.engine), 'referee_sha256': digest_file(args.referee),
                             'eval_sha256': digest_file(args.eval_file), 'games': rows})
    print(f'{len(rows)} positions, {summary}')


if __name__ == '__main__':
    main()
