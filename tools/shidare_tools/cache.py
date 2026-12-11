"""SHA-256 チェックサム付きの共通 SQLite 結果キャッシュ。"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from .files import connect_database, output_lock

_TABLE_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


class ResultCache:
    """JSON 結果の永続キャッシュ（SHA-256 改ざん検査付き）。

    source に Path を渡すと SQLite ファイルを所有して開閉し（lock_path 指定時は排他ロック併用）、
    既存の sqlite3.Connection を渡すとその接続上にテーブルを作成して共有する。
    """

    def __init__(self, source, table='cache', *, lock_path=None):
        if not _TABLE_NAME.fullmatch(table):
            raise ValueError(f'Invalid cache table name: {table!r}')
        self.table = table
        self._stack = ExitStack()
        self._owns_connection = not isinstance(source, sqlite3.Connection)
        try:
            if lock_path is not None:
                self._stack.enter_context(output_lock(lock_path))
            if self._owns_connection:
                path = Path(source)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.db = self._stack.enter_context(connect_database(path))
            else:
                self.db = source
            self.db.execute(
                f'CREATE TABLE IF NOT EXISTS {self.table} '
                '(id TEXT PRIMARY KEY, payload TEXT NOT NULL, checksum TEXT NOT NULL) WITHOUT ROWID'
            )
        except BaseException:
            self._stack.close()
            raise

    def get(self, key, *, error_message=None):
        row = self.db.execute(f'SELECT payload, checksum FROM {self.table} WHERE id=?', (key,)).fetchone()
        if row is None:
            return None
        payload, checksum = row
        if hashlib.sha256(payload.encode('utf-8')).hexdigest() != checksum:
            raise ValueError(error_message or f'Cached entry checksum mismatch in {self.table}: {key}')
        return json.loads(payload)

    def has(self, key) -> bool:
        return self.db.execute(f'SELECT 1 FROM {self.table} WHERE id=?', (key,)).fetchone() is not None

    def put(self, key, value, *, commit=True):
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False)
        checksum = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        self.db.execute(f'INSERT OR REPLACE INTO {self.table} VALUES (?,?,?)', (key, payload, checksum))
        if commit:
            self.db.commit()

    def commit(self):
        self.db.commit()

    def close(self):
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
