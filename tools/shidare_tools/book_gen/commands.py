"""自己探索定跡の生成コマンド群（init / expand / deepen / inject / status）。"""
from __future__ import annotations

from collections import Counter
from datetime import date
import json
from pathlib import Path

from ..cli import parse_usi_options
from ..engines import EnginePool, Referee, replay, start_search_engine
from ..files import digest_file
from ..parallel import WorkerPool
from ..usi import MOVE, START_KEY, key, position_command
from .minimax import (
    compute_minimax,
    find_holes,
    principal_path_keys,
    pv_line,
    select_frontier,
    to_our_perspective,
)
from .store import BookStore, SCHEMA_VERSION


def parse_sides(text):
    if text == 'both':
        return ['b', 'w']
    if text == 'black':
        return ['b']
    if text == 'white':
        return ['w']
    raise ValueError(f'Unsupported side: {text!r}')


def verify_engine_matches(meta, executable, eval_file, allow_change=False):
    eng_sha = digest_file(executable)
    eval_sha = digest_file(eval_file) if eval_file else None
    if not allow_change:
        if meta['engine_sha256'] != eng_sha:
            raise ValueError('Engine binary differs from work DB metadata (use --allow-engine-change to override)')
        if meta['eval_sha256'] != eval_sha:
            raise ValueError('EvalFile differs from work DB metadata (use --allow-engine-change to override)')
    return eng_sha, eval_sha


def init_work_db(args):
    if args.work_db.exists():
        raise ValueError(f'Work DB already exists: {args.work_db}')
    sides = parse_sides(args.sides)
    extra_options = parse_usi_options(args.option)
    engine_path = args.engine.resolve()
    eval_path = args.eval_file.resolve() if args.eval_file else None
    if not engine_path.is_file():
        raise FileNotFoundError(f'Engine not found: {engine_path}')
    if eval_path and not eval_path.is_file():
        raise FileNotFoundError(f'EvalFile not found: {eval_path}')

    with start_search_engine(engine_path, eval_path, threads=1, hash_mb=16,
                             extra_options=extra_options, multipv=1) as eng:
        identity = list(eng.identity)
        ready_output = list(eng.ready_output)

    with Referee([str(args.referee.resolve())]) as ref:
        root_state = ref.state('position startpos')
        if key(root_state['sfen']) != START_KEY:
            raise RuntimeError(f"Unexpected startpos SFEN: {root_state['sfen']}")
        for move in args.first_moves:
            if move not in root_state['legal']:
                raise ValueError(f'Illegal --first-moves entry: {move}')
        for move in args.opp_first_moves:
            if move not in root_state['legal']:
                raise ValueError(f'Illegal --opp-first-moves entry: {move}')

    metadata = {
        'schema_version': SCHEMA_VERSION,
        'source_type': 'self-search',
        'created_on': date.today().isoformat(),
        'sides': sides,
        'max_ply': args.max_ply,
        'first_moves': list(args.first_moves),
        'opp_first_moves': list(args.opp_first_moves),
        'engine_path': str(engine_path),
        'engine_sha256': digest_file(engine_path),
        'engine_identity': identity,
        'eval_file': str(eval_path) if eval_path else None,
        'eval_sha256': digest_file(eval_path) if eval_path else None,
        'eval_loaded_lines': [line for line in ready_output if 'evaluation ' in line],
        'extra_options': extra_options,
        'referee_sha256': digest_file(args.referee),
        'total_searches': 0,
    }

    BookStore.create_database(args.work_db, metadata, root_state['sfen'], sides)
    print(json.dumps({
        'work_db': str(args.work_db), 'sides': sides, 'max_ply': args.max_ply,
        'first_moves': args.first_moves, 'engine_identity': identity,
        'eval_loaded': metadata['eval_loaded_lines'],
    }, ensure_ascii=False, indent=2))


def _apply_search_result(store: BookStore, referee, node, active_sides, result,
                         search_nodes, search_multipv, meta, args):
    entries = result['entries']
    if not entries:
        raise RuntimeError(f"Engine returned no exact search score at {node['sfen']}")
    best = entries[0]
    new_children = 0
    store.update_node_eval(node, best, result['depth'], search_nodes, search_multipv)

    can_expand = node['ply'] < meta['max_ply']
    for our_side in active_sides:
        is_our_turn = (node['side'] == our_side)
        selected_moves = []
        if can_expand:
            if is_our_turn:
                candidates = entries
                if node['key'] == START_KEY and our_side == 'b' and meta['first_moves']:
                    allowed = set(meta['first_moves'])
                    candidates = [e for e in entries if e['move'] in allowed]
                selected_moves = [e['move'] for e in candidates[:args.our_branching]]
            else:
                our_eval = to_our_perspective(best['score'], node['side'], our_side)
                pruned = (not node['pinned'] and our_eval is not None
                          and our_eval >= args.prune_advantage)
                if not pruned:
                    margin = args.early_opp_margin if node['ply'] <= args.early_ply else args.opp_margin
                    selected_moves = [e['move'] for e in entries
                                      if e['score'] >= best['score'] - margin][:args.opp_branching]
                    if node['key'] == START_KEY and our_side == 'w':
                        for m in meta.get('opp_first_moves', ()):
                            if m not in selected_moves:
                                selected_moves.append(m)

        selected_set = set(selected_moves)
        entry_by_move = {e['move']: e for e in entries}

        for move in list(entry_by_move) + [m for m in selected_moves if m not in entry_by_move]:
            e = entry_by_move.get(move)
            expand_this = move in selected_set
            if expand_this:
                child_key, _ = store.ensure_child_node(referee, node, move, our_side, mark_pinned=False)
                new_children += 1
            else:
                state = referee.state(position_command(node['history'] + [move]))
                child_key = key(state['sfen'])
            store.upsert_edge(
                node['key'], move, child_key,
                score=e['score'] if e else None,
                depth=e['depth'] if e else 0,
                nodes_count=search_nodes if e else 0,
                pv=e['pv'] if e else [],
                expand_black=(expand_this and our_side == 'b'),
                expand_white=(expand_this and our_side == 'w'),
                injected=False,
            )

    if node['pinned']:
        store.clear_pinned(node['key'])
    return new_children


def expand_work_db(args):
    extra_options = parse_usi_options(args.option)
    with BookStore(args.work_db) as store:
        meta = store.read_metadata()
        engine_path = (args.engine or Path(meta['engine_path'])).resolve()
        eval_path = args.eval_file.resolve() if args.eval_file else (
            Path(meta['eval_file']).resolve() if meta.get('eval_file') else None)
        verify_engine_matches(meta, engine_path, eval_path, allow_change=args.allow_engine_change)
        sides = parse_sides(args.sides) if args.sides else list(meta['sides'])
        max_ply = meta['max_ply']

        completed = 0
        batch_size = args.batch_size or max(args.workers * 4, 4)

        with EnginePool(args.workers, engine_path, eval_path, args.threads, args.hash,
                        extra_options) as pool, \
                Referee([str(args.referee.resolve())]) as ref:
            nodes, edges = store.load_graph()
            mm = store.persist_minimax(nodes, edges, sides)

            while completed < args.budget_searches:
                if args.max_positions and len(nodes) >= args.max_positions:
                    print(f'reached --max-positions {args.max_positions}', flush=True)
                    break

                remaining = args.budget_searches - completed
                frontier = select_frontier(
                    nodes, edges, sides, mm, max_ply, args.prune_advantage,
                    min(batch_size, remaining), ply_penalty=args.ply_penalty
                )
                if not frontier:
                    print('no remaining frontier nodes', flush=True)
                    break

                tasks = []
                for u, active_sides, _ in frontier:
                    node = nodes[u]
                    any_our = any(node['side'] == s for s in active_sides)
                    any_opp = any(node['side'] != s for s in active_sides)
                    search_nodes = max(args.our_nodes if any_our else 0,
                                       args.opp_nodes if any_opp else 0)
                    mpv = max(args.our_multipv if any_our else 1,
                              args.opp_multipv if any_opp else 1)
                    restricted = None
                    if (u == START_KEY and active_sides == ['b'] and meta['first_moves']
                            and len(meta['first_moves']) >= 1):
                        restricted = list(meta['first_moves'])
                        mpv = min(mpv, len(restricted))
                    tasks.append((u, active_sides, node, search_nodes, mpv, restricted))

                def run_task(task):
                    _, _, node, s_nodes, mpv, restricted = task
                    return pool.search(
                        node['history'], s_nodes, mpv,
                        restricted_moves=restricted, depth=args.depth,
                        clear_hash=args.clear_hash, timeout=args.timeout,
                    )

                try:
                    with WorkerPool(args.workers) as worker_pool:
                        for task, result in worker_pool.imap_unordered(tasks, run_task):
                            u, active_sides, node, s_nodes, mpv, _ = task
                            if u == START_KEY and 'b' in active_sides and meta['first_moves']:
                                present = {e['move'] for e in result['entries']}
                                missing = [m for m in meta['first_moves'] if m not in present]
                                if missing:
                                    extra = pool.search(
                                        node['history'], args.our_nodes, len(missing),
                                        restricted_moves=missing, depth=args.depth,
                                        clear_hash=args.clear_hash, timeout=args.timeout,
                                    )
                                    merged = {e['move']: e for e in result['entries']}
                                    for e in extra['entries']:
                                        merged.setdefault(e['move'], e)
                                    result['entries'] = sorted(
                                        merged.values(), key=lambda e: (-e['score'], e['move']))
                            _apply_search_result(store, ref, node, active_sides, result,
                                                 s_nodes, mpv, meta, args)
                            completed += 1
                except BaseException:
                    store.commit()
                    raise

                store.increment_searches(meta, len(tasks))
                store.commit()

                nodes, edges = store.load_graph()
                mm = store.persist_minimax(nodes, edges, sides)
                summary = {s: mm[s]['values'].get(START_KEY) for s in sides}
                print(f'expand {completed}/{args.budget_searches}: nodes={len(nodes)}, root_minimax={summary}',
                      flush=True)


def deepen_work_db(args):
    """Re-search holes (weak OUR branches) and principal leaves with a larger node budget."""
    extra_options = parse_usi_options(args.option)
    with BookStore(args.work_db) as store:
        meta = store.read_metadata()
        engine_path = (args.engine or Path(meta['engine_path'])).resolve()
        eval_path = args.eval_file.resolve() if args.eval_file else (
            Path(meta['eval_file']).resolve() if meta.get('eval_file') else None)
        verify_engine_matches(meta, engine_path, eval_path, allow_change=args.allow_engine_change)
        sides = parse_sides(args.sides) if args.sides else list(meta['sides'])

        nodes, edges = store.load_graph()
        mm = store.persist_minimax(nodes, edges, sides)
        before = {s: mm[s]['values'].get(START_KEY) for s in sides}

        holes = find_holes(nodes, edges, sides, mm, args.black_floor, args.white_floor,
                           first_moves=meta.get('first_moves'))
        targets = []
        seen = set()

        for h in holes:
            if h['key'] in seen:
                continue
            seen.add(h['key'])
            targets.append((h['key'], h['our_side'], 'hole', h))
            if len(targets) >= args.max_targets:
                break

        if len(targets) < args.max_targets:
            for our_side in sides:
                for u in principal_path_keys(mm[our_side]):
                    if u in seen:
                        continue
                    node = nodes[u]
                    if node['outcome'] != 'none':
                        continue
                    if not mm[our_side]['dag'].get(u) and node['eval_nodes'] < args.nodes:
                        seen.add(u)
                        targets.append((u, our_side, 'pv_leaf', None))
                        if len(targets) >= args.max_targets:
                            break

        if not targets:
            print(json.dumps({'deepened': 0, 'root_minimax': before}, indent=2))
            return

        tasks = []
        for u, our_side, kind, hole in targets:
            node = nodes[u]
            mpv = args.multipv if kind == 'hole' else 1
            restricted = None
            if u == START_KEY and our_side == 'b' and meta['first_moves']:
                restricted = list(meta['first_moves'])
                mpv = min(mpv, len(restricted))
            tasks.append((u, our_side, kind, hole, mpv, restricted))

        with EnginePool(args.workers, engine_path, eval_path, args.threads, args.hash,
                        extra_options) as pool, \
                Referee([str(args.referee.resolve())]) as ref:

            def run_task(task):
                u, _, _, _, mpv, restricted = task
                return pool.search(
                    nodes[u]['history'], args.nodes, mpv,
                    restricted_moves=restricted, depth=args.depth,
                    clear_hash=args.clear_hash, timeout=args.timeout,
                )

            try:
                with WorkerPool(args.workers) as worker_pool:
                    for task, result in worker_pool.imap_unordered(tasks, run_task):
                        u, our_side, kind, hole, mpv, _ = task
                        entries = result['entries']
                        if not entries:
                            continue
                        node = nodes[u]
                        best = entries[0]
                        store.update_node_eval(node, best, result['depth'], args.nodes, mpv)
                        if kind == 'hole' and node['ply'] < meta['max_ply']:
                            exp_field = 'expanded_black' if our_side == 'b' else 'expanded_white'
                            already = {e['move'] for e in edges.get(u, ()) if e[exp_field]}
                            for e in entries:
                                child_state = ref.state(position_command(node['history'] + [e['move']]))
                                ck = key(child_state['sfen'])
                                store.upsert_edge(
                                    u, e['move'], ck, e['score'], e['depth'], args.nodes, e['pv'],
                                    expand_black=False, expand_white=False, injected=False,
                                )
                            alt_to_activate = next((e for e in entries if e['move'] not in already), None)
                            if alt_to_activate is not None and (
                                    hole is None or alt_to_activate['score'] > hole['minimax']):
                                ck, _ = store.ensure_child_node(ref, node, alt_to_activate['move'],
                                                                our_side, mark_pinned=True)
                                store.upsert_edge(
                                    u, alt_to_activate['move'], ck,
                                    alt_to_activate['score'], alt_to_activate['depth'],
                                    args.nodes, alt_to_activate['pv'],
                                    expand_black=(our_side == 'b'),
                                    expand_white=(our_side == 'w'),
                                    injected=False,
                                )
            except BaseException:
                store.commit()
                raise

            store.increment_searches(meta, len(targets))
            store.commit()

        nodes, edges = store.load_graph()
        mm = store.persist_minimax(nodes, edges, sides)
        after = {s: mm[s]['values'].get(START_KEY) for s in sides}
        print(json.dumps({'deepened': len(targets), 'before': before, 'after': after},
                         ensure_ascii=False, indent=2))


def extract_move_sequences(path):
    """Read USI move sequences from match JSON or line-oriented USI text files."""
    text = path.read_text(encoding='utf-8').strip()
    if not text:
        return []
    if path.suffix.lower() == '.json' or text.startswith(('{', '[')):
        data = json.loads(text)
        sequences = []
        if isinstance(data, dict):
            if isinstance(data.get('moves'), list):
                sequences.append(data['moves'])
            for item in data.get('games', ()):
                if isinstance(item, dict) and isinstance(item.get('moves'), list):
                    sequences.append(item['moves'])
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and isinstance(item.get('moves'), list):
                    sequences.append(item['moves'])
                elif isinstance(item, list):
                    sequences.append(item)
        return sequences

    sequences = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('position startpos moves '):
            line = line[len('position startpos moves '):]
        moves = line.split()
        if moves and all(MOVE.fullmatch(m) for m in moves):
            sequences.append(moves)
        else:
            raise ValueError(f'Invalid USI move line in {path}: {raw!r}')
    return sequences


def inject_work_db(args):
    """Inject opening move sequences (e.g. from external match tests) as pinned positions."""
    sequences = []
    for path in args.input:
        sequences.extend(extract_move_sequences(path))
    if not sequences:
        raise ValueError('No move sequences found in input files')

    with BookStore(args.work_db) as store, Referee([str(args.referee.resolve())]) as ref:
        meta = store.read_metadata()
        sides = parse_sides(args.sides) if args.sides else list(meta['sides'])
        limit_ply = min(args.max_ply or meta['max_ply'], meta['max_ply'])

        injected_nodes = 0
        injected_edges = 0
        first_moves_set = set(meta.get('first_moves') or ())
        for seq in sequences:
            clipped = seq[:limit_ply]
            if not clipped:
                continue
            states = list(replay(ref, 'position startpos', clipped, label='Injected game'))
            for our_side in sides:
                if our_side == 'b' and first_moves_set and clipped[0] not in first_moves_set:
                    continue
                for ply, move in enumerate(clipped):
                    parent_state = states[ply]
                    child_state = states[ply + 1]
                    parent_key = key(parent_state['sfen'])
                    child_key = key(child_state['sfen'])
                    parent_history = clipped[:ply]
                    parent_node = {'key': parent_key, 'history': parent_history}

                    store.ensure_parent_node(
                        parent_key, parent_state['sfen'], parent_history, ply,
                        parent_state['side'], parent_state['outcome'], our_side,
                        pin_if_our=True,
                    )
                    mark_pin = (child_state['side'] == our_side and child_state['outcome'] == 'none')
                    store.ensure_child_node(ref, parent_node, move, our_side, mark_pinned=mark_pin)
                    if mark_pin:
                        injected_nodes += 1
                    store.upsert_edge(
                        parent_key, move, child_key,
                        score=None, depth=0, nodes_count=0, pv=[],
                        expand_black=(our_side == 'b'),
                        expand_white=(our_side == 'w'),
                        injected=True,
                    )
                    injected_edges += 1

        store.commit()
        nodes, edges = store.load_graph()
        store.persist_minimax(nodes, edges, meta['sides'])
        print(json.dumps({
            'sequences': len(sequences),
            'pinned_our_nodes': injected_nodes,
            'injected_edges': injected_edges,
            'total_nodes': len(nodes),
        }, indent=2))


def status_work_db(args):
    """Read-only status report: work DB を一切変更せずメモリ上で Minimax・PV・holes を集計する。"""
    with BookStore(args.work_db, read_only=True) as store:
        meta = store.read_metadata()
        nodes, edges = store.load_graph()
        sides = list(meta['sides'])
        mm = {our_side: compute_minimax(nodes, edges, our_side) for our_side in sides}
        ply_counts = Counter(n.ply for n in nodes.values() if n.eval_nodes > 0)
        holes = find_holes(nodes, edges, sides, mm, args.black_floor, args.white_floor,
                           first_moves=meta.get('first_moves'))
        report = {
            'work_db': str(args.work_db),
            'sides': sides,
            'max_ply': meta['max_ply'],
            'total_nodes': len(nodes),
            'evaluated_nodes': sum(1 for n in nodes.values() if n.eval_nodes > 0),
            'pinned_nodes': sum(1 for n in nodes.values() if n.pinned),
            'total_searches': meta.get('total_searches', 0),
            'root_minimax': {s: mm[s]['values'].get(START_KEY) for s in sides},
            'principal_lines': {s: pv_line(mm[s]) for s in sides},
            'evaluated_by_ply': dict(sorted(ply_counts.items())),
            'top_holes': holes[:10],
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
