"""自己探索定跡の SQLite 永続ストア（BookNode / BookEdge / BookStore）。"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path

from ..files import connect_database, output_lock
from ..usi import START_KEY, key, position_command
from .minimax import compute_minimax

SCHEMA_VERSION = 1
DEFAULT_FIRST_MOVES = ['2g2f']
DEFAULT_OPP_FIRST_MOVES = ['2g2f', '7g7f', '5g5f', '6g6f', '3g3f', '2h6h', '2h7h', '2h5h']

_SCHEMA_SQL = '''
    CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE nodes (
        key TEXT PRIMARY KEY,
        sfen TEXT NOT NULL,
        history TEXT NOT NULL,
        ply INTEGER NOT NULL,
        side TEXT NOT NULL,
        in_black INTEGER NOT NULL DEFAULT 0,
        in_white INTEGER NOT NULL DEFAULT 0,
        pinned INTEGER NOT NULL DEFAULT 0,
        outcome TEXT NOT NULL DEFAULT 'none',
        eval_score INTEGER,
        eval_depth INTEGER NOT NULL DEFAULT 0,
        eval_nodes INTEGER NOT NULL DEFAULT 0,
        eval_multipv INTEGER NOT NULL DEFAULT 0,
        eval_pv TEXT,
        minimax_black INTEGER,
        minimax_white INTEGER,
        minimax_depth_black INTEGER NOT NULL DEFAULT 0,
        minimax_depth_white INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE edges (
        parent_key TEXT NOT NULL,
        move TEXT NOT NULL,
        child_key TEXT NOT NULL,
        score INTEGER,
        depth INTEGER NOT NULL DEFAULT 0,
        nodes INTEGER NOT NULL DEFAULT 0,
        pv TEXT,
        expanded_black INTEGER NOT NULL DEFAULT 0,
        expanded_white INTEGER NOT NULL DEFAULT 0,
        injected INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (parent_key, move)
    );
    CREATE INDEX idx_edges_child ON edges(child_key);
'''


@dataclass
class BookNode:
    key: str
    sfen: str
    history: list[str]
    ply: int
    side: str
    in_black: bool
    in_white: bool
    pinned: bool
    outcome: str
    eval_score: int | None = None
    eval_depth: int = 0
    eval_nodes: int = 0
    eval_multipv: int = 0
    eval_pv: list[str] | None = None
    minimax_black: int | None = None
    minimax_white: int | None = None
    minimax_depth_black: int = 0
    minimax_depth_white: int = 0

    def __getitem__(self, item):
        return getattr(self, item)


@dataclass
class BookEdge:
    parent_key: str
    move: str
    child_key: str
    score: int | None
    depth: int
    nodes: int
    pv: list[str]
    expanded_black: bool
    expanded_white: bool
    injected: bool = False

    def __getitem__(self, item):
        return getattr(self, item)


class BookStore:
    """work DB への型付きアクセス層。書き込み時は排他ロック、参照時は真の read-only 接続を使う。"""

    def __init__(self, path: Path, *, read_only: bool = False):
        self.path = Path(path)
        self.read_only = read_only
        self._stack = ExitStack()
        self.db = None

    @classmethod
    def create_database(cls, target_path: Path, metadata: dict, root_sfen: str, sides: list[str]):
        """新規 work DB を一時ファイルへ原子的に構築して配置する。"""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = target_path.with_suffix('.init.sqlite')
        if temporary.exists():
            temporary.unlink()
        with connect_database(temporary) as db:
            db.executescript(_SCHEMA_SQL)
            db.executemany('INSERT INTO metadata VALUES (?,?)',
                           [(k, json.dumps(v, ensure_ascii=False)) for k, v in metadata.items()])
            db.execute(
                '''INSERT INTO nodes (key, sfen, history, ply, side, in_black, in_white, pinned, outcome)
                   VALUES (?,?,?,?,?,?,?,?,?)''',
                (START_KEY, root_sfen, '[]', 0, 'b',
                 int('b' in sides), int('w' in sides), 0, 'none')
            )
        temporary.replace(target_path)

    def __enter__(self):
        if not self.path.is_file():
            raise FileNotFoundError(f'Work DB not found: {self.path}')
        try:
            if self.read_only:
                uri = f'file:{self.path.resolve()}?mode=ro'
                self.db = self._stack.enter_context(connect_database(uri, uri=True))
            else:
                lock_path = self.path.with_name(self.path.name + '.lock')
                self._stack.enter_context(output_lock(lock_path))
                self.db = self._stack.enter_context(connect_database(self.path))
        except BaseException:
            self._stack.close()
            raise
        return self

    def __exit__(self, *_):
        self._stack.close()
        self.db = None

    def read_metadata(self):
        meta = {k: json.loads(v) for k, v in self.db.execute('SELECT key, value FROM metadata')}
        if meta.get('schema_version') != SCHEMA_VERSION:
            raise ValueError(f"Unsupported work DB schema_version: {meta.get('schema_version')}")
        return meta

    def load_graph(self):
        nodes: dict[str, BookNode] = {}
        for row in self.db.execute(
            '''SELECT key, sfen, history, ply, side, in_black, in_white, pinned, outcome,
                      eval_score, eval_depth, eval_nodes, eval_multipv, eval_pv,
                      minimax_black, minimax_white, minimax_depth_black, minimax_depth_white
               FROM nodes'''
        ):
            nodes[row[0]] = BookNode(
                key=row[0], sfen=row[1], history=json.loads(row[2]),
                ply=row[3], side=row[4],
                in_black=bool(row[5]), in_white=bool(row[6]),
                pinned=bool(row[7]), outcome=row[8],
                eval_score=row[9], eval_depth=row[10], eval_nodes=row[11],
                eval_multipv=row[12], eval_pv=json.loads(row[13]) if row[13] else [],
                minimax_black=row[14], minimax_white=row[15],
                minimax_depth_black=row[16], minimax_depth_white=row[17],
            )
        edges: dict[str, list[BookEdge]] = defaultdict(list)
        for row in self.db.execute(
            '''SELECT parent_key, move, child_key, score, depth, nodes, pv,
                      expanded_black, expanded_white, injected
               FROM edges ORDER BY parent_key, move'''
        ):
            edges[row[0]].append(BookEdge(
                parent_key=row[0], move=row[1], child_key=row[2],
                score=row[3], depth=row[4], nodes=row[5],
                pv=json.loads(row[6]) if row[6] else [],
                expanded_black=bool(row[7]), expanded_white=bool(row[8]),
                injected=bool(row[9]),
            ))
        return nodes, edges

    def persist_minimax(self, nodes, edges, sides):
        """Minimax を計算し、値が変化したノードだけを差分 UPDATE する。"""
        results = {}
        for our_side in sides:
            res = compute_minimax(nodes, edges, our_side)
            results[our_side] = res
            val_attr = 'minimax_black' if our_side == 'b' else 'minimax_white'
            dep_attr = 'minimax_depth_black' if our_side == 'b' else 'minimax_depth_white'
            updates = []
            reachable = res['reachable']
            for u, node in nodes.items():
                new_val = res['values'].get(u) if u in reachable else None
                new_dep = res['depths'].get(u, 0) if u in reachable else 0
                if getattr(node, val_attr) != new_val or getattr(node, dep_attr) != new_dep:
                    updates.append((new_val, new_dep, u))
                    setattr(node, val_attr, new_val)
                    setattr(node, dep_attr, new_dep)
            if updates:
                self.db.executemany(
                    f'UPDATE nodes SET {val_attr}=?, {dep_attr}=? WHERE key=?', updates
                )
        self.db.commit()
        return results

    def ensure_parent_node(self, node_key, sfen, history, ply, side, outcome, our_side, pin_if_our=False):
        if self.db.execute('SELECT 1 FROM nodes WHERE key=?', (node_key,)).fetchone() is None:
            self.db.execute(
                '''INSERT INTO nodes (key, sfen, history, ply, side, in_black, in_white, pinned, outcome)
                   VALUES (?,?,?,?,?,?,?,?,?)''',
                (node_key, sfen, json.dumps(history), ply, side,
                 int(our_side == 'b'), int(our_side == 'w'), 0, outcome)
            )
        else:
            col = 'in_black' if our_side == 'b' else 'in_white'
            self.db.execute(f'UPDATE nodes SET {col}=1 WHERE key=?', (node_key,))
        if pin_if_our and side == our_side and outcome == 'none':
            self.db.execute('UPDATE nodes SET pinned=1 WHERE key=?', (node_key,))

    def clear_pinned(self, node_key):
        self.db.execute('UPDATE nodes SET pinned=0 WHERE key=?', (node_key,))

    def ensure_child_node(self, referee, parent_node, move, our_side, mark_pinned=False):
        history = parent_node['history'] + [move]
        state = referee.state(position_command(history))
        child_sfen = state['sfen']
        child_key = key(child_sfen)
        child_side = 'b' if state['side'] == 'b' else 'w'
        child_ply = len(history)
        outcome = state['outcome']

        row = self.db.execute('SELECT history, ply, in_black, in_white, pinned FROM nodes WHERE key=?',
                              (child_key,)).fetchone()
        if row is None:
            self.db.execute(
                '''INSERT INTO nodes
                   (key, sfen, history, ply, side, in_black, in_white, pinned, outcome)
                   VALUES (?,?,?,?,?,?,?,?,?)''',
                (child_key, child_sfen, json.dumps(history), child_ply, child_side,
                 int(our_side == 'b'), int(our_side == 'w'), int(mark_pinned), outcome)
            )
        else:
            old_ply, in_b, in_w, old_pin = row[1], row[2], row[3], row[4]
            new_in_b = in_b or int(our_side == 'b')
            new_in_w = in_w or int(our_side == 'w')
            new_pin = old_pin or int(mark_pinned)
            if child_ply < old_ply:
                self.db.execute(
                    '''UPDATE nodes SET sfen=?, history=?, ply=?, in_black=?, in_white=?,
                       pinned=?, outcome=? WHERE key=?''',
                    (child_sfen, json.dumps(history), child_ply, new_in_b, new_in_w,
                     new_pin, outcome, child_key)
                )
            else:
                self.db.execute(
                    'UPDATE nodes SET in_black=?, in_white=?, pinned=?, outcome=? WHERE key=?',
                    (new_in_b, new_in_w, new_pin, outcome, child_key)
                )
        return child_key, outcome

    def upsert_edge(self, parent_key, move, child_key, score, depth, nodes_count, pv,
                    expand_black=False, expand_white=False, injected=False):
        row = self.db.execute(
            '''SELECT score, depth, nodes, pv, expanded_black, expanded_white, injected
               FROM edges WHERE parent_key=? AND move=?''',
            (parent_key, move)
        ).fetchone()
        if row is None:
            self.db.execute(
                '''INSERT INTO edges
                   (parent_key, move, child_key, score, depth, nodes, pv,
                    expanded_black, expanded_white, injected)
                   VALUES (?,?,?,?,?,?,?,?,?,?)''',
                (parent_key, move, child_key, score, depth, nodes_count, json.dumps(pv or []),
                 int(expand_black), int(expand_white), int(injected))
            )
        else:
            old_score, old_depth, old_nodes, old_pv, old_eb, old_ew, old_inj = row
            if score is not None and (old_score is None or nodes_count >= old_nodes or depth > old_depth):
                use_score, use_depth, use_nodes, use_pv = score, depth, nodes_count, json.dumps(pv or [])
            else:
                use_score, use_depth, use_nodes, use_pv = old_score, old_depth, old_nodes, old_pv
            self.db.execute(
                '''UPDATE edges SET child_key=?, score=?, depth=?, nodes=?, pv=?,
                   expanded_black=?, expanded_white=?, injected=?
                   WHERE parent_key=? AND move=?''',
                (child_key, use_score, use_depth, use_nodes, use_pv,
                 old_eb or int(expand_black), old_ew or int(expand_white),
                 old_inj or int(injected), parent_key, move)
            )

    def update_node_eval(self, node, best, depth, search_nodes, multipv):
        if search_nodes >= node['eval_nodes'] or depth > node['eval_depth']:
            self.db.execute(
                '''UPDATE nodes SET eval_score=?, eval_depth=?, eval_nodes=?, eval_multipv=?, eval_pv=?
                   WHERE key=?''',
                (best['score'], depth, search_nodes, multipv, json.dumps(best['pv']), node['key'])
            )

    def increment_searches(self, meta, delta):
        meta['total_searches'] = meta.get('total_searches', 0) + delta
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('total_searches', ?)",
                        (json.dumps(meta['total_searches']),))

    def commit(self):
        self.db.commit()
