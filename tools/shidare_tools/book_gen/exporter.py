"""自己探索定跡の DB2016 書き出し（read-only DB 接続 + 審判検証 + メタデータ契約）。"""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path

from ..book import write_book
from ..engines import Referee
from ..files import atomic_write, code_fingerprint, write_json
from ..usi import START_KEY, position_command
from .commands import parse_sides
from .minimax import compute_minimax, pv_line, to_our_perspective
from .rights import build_rights_documents
from .store import BookStore, SCHEMA_VERSION


def export_book_from_store(args, *, entry_file=__file__):
    """work DB をリードオンリーで読み、Minimax 最善手を DB2016 形式・根拠 JSON・任意権利書へ書き出す。"""
    with BookStore(args.work_db, read_only=True) as store, Referee([str(args.referee.resolve())]) as ref:
        meta = store.read_metadata()
        sides = parse_sides(args.sides) if args.sides else list(meta['sides'])
        nodes, edges = store.load_graph()
        mm = {our_side: compute_minimax(nodes, edges, our_side) for our_side in sides}

        provenance = []
        exported_keys = set()

        for our_side in sides:
            res = mm[our_side]
            dag = res['dag']
            for u in sorted(res['reachable']):
                node = nodes[u]
                if node.side != our_side or node.outcome != 'none' or u in exported_keys:
                    continue

                state = ref.state(position_command(node.history))
                if state['sfen'] != node.sfen or state['outcome'] != 'none':
                    continue

                ranked = []
                allowed_first = (set(meta['first_moves'])
                                 if u == START_KEY and our_side == 'b' and meta.get('first_moves')
                                 else None)
                for e in dag.get(u, ()):
                    if e.move not in state['legal']:
                        continue
                    if allowed_first is not None and e.move not in allowed_first:
                        continue
                    v = e.child_key
                    child = nodes[v]
                    if child.outcome in ('draw', 'win'):
                        continue
                    score = res['values'].get(v)
                    if score is None:
                        if e.score is None:
                            continue
                        score = to_our_perspective(e.score, node.side, our_side)
                    depth = max(res['depths'].get(v, 0) + 1 if res['values'].get(v) is not None else e.depth,
                                e.depth, 1)
                    if depth < args.min_depth:
                        continue
                    count = max(res['subtree_size'].get(v, 1), 1)
                    ranked.append((score, depth, count, e, child))

                if not ranked:
                    continue

                ranked.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3].move))
                best_score = ranked[0][0]

                entries = []
                for score, depth, count, e, child in ranked:
                    if entries and score < best_score - args.export_margin:
                        continue
                    if len(entries) >= args.max_candidates:
                        break

                    ponder = 'none'
                    ref.state(position_command(node.history))
                    after_state = ref.state('move ' + e.move)
                    if after_state['outcome'] == 'none':
                        opp_best = res['best_edge'].get(child.key)
                        cand_ponder = opp_best['move'] if opp_best else (
                            e.pv[1] if len(e.pv) >= 2 else None)
                        if cand_ponder and cand_ponder in after_state['legal']:
                            ponder = cand_ponder

                    entries.append({
                        'move': e.move,
                        'ponder': ponder,
                        'score': int(score),
                        'depth': int(depth),
                        'count': int(count),
                    })

                if entries:
                    exported_keys.add(u)
                    provenance.append({
                        'sfen': node.sfen,
                        'history': node.history,
                        'our_side': our_side,
                        'minimax_score': res['values'].get(u),
                        'leaf_score': node.eval_score,
                        'leaf_depth': node.eval_depth,
                        'leaf_nodes': node.eval_nodes,
                        'entries': entries,
                    })

        if not provenance:
            raise ValueError('No exportable positions found; run expand first')

        provenance.sort(key=lambda p: p['sfen'])
        content = write_book(provenance, meta['max_ply'])
        book_sha = hashlib.sha256(content).hexdigest()
        is_shidare_only = any(line.startswith('id name Shidare') for line in meta['engine_identity'])

        report = {
            'schema_version': SCHEMA_VERSION,
            'source_type': 'self-search',
            'created_on': meta['created_on'],
            'exported_on': date.today().isoformat(),
            'sides': sides,
            'max_ply': meta['max_ply'],
            'first_moves': meta['first_moves'],
            'opp_first_moves': meta.get('opp_first_moves', []),
            'engine_identity': meta['engine_identity'],
            'engine_sha256': meta['engine_sha256'],
            'eval_file': Path(meta['eval_file']).name if meta.get('eval_file') else None,
            'eval_sha256': meta.get('eval_sha256'),
            'eval_loaded_lines': meta.get('eval_loaded_lines', []),
            'total_searches': meta.get('total_searches', 0),
            'code_sha256': code_fingerprint(entry_file),
            'export_settings': {
                'max_candidates': args.max_candidates,
                'export_margin_cp': args.export_margin,
                'min_depth': args.min_depth,
                'selection': 'minimax backed-up value order on cycle-free repertoire DAG',
            },
            'root_minimax': {s: mm[s]['values'].get(START_KEY) for s in sides},
            'principal_lines': {s: pv_line(mm[s]) for s in sides},
            'book_sha256': book_sha,
            'positions': len(provenance),
            'entries': sum(len(p['entries']) for p in provenance),
            'redistribution_status': (
                'Self-generated by Shidare without external game records or external evaluation'
                if is_shidare_only else
                'Generated with an external engine; verify engine/eval redistribution terms before release'
            ),
        }

        write_json(args.output.with_suffix('.json'), report)
        atomic_write(args.output.with_suffix('.positions.jsonl'),
                     b''.join((json.dumps(p, ensure_ascii=False, sort_keys=True) + '\n').encode('utf-8')
                              for p in provenance))
        atomic_write(args.output, content)

        if args.write_rights:
            notice_text, rights = build_rights_documents(report, args.output)
            notice_path = args.notice or args.output.with_name('NOTICE.txt')
            rights_path = args.redistribution or args.output.with_name('redistribution.json')
            atomic_write(notice_path, notice_text.encode('utf-8'))
            write_json(rights_path, rights)

        print(json.dumps({
            'output': str(args.output),
            'positions': report['positions'],
            'entries': report['entries'],
            'root_minimax': report['root_minimax'],
            'book_sha256': book_sha,
        }, ensure_ascii=False, indent=2))
