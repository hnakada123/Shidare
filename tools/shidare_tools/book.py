"""YaneuraOu DB2016 形式の定跡テキストの読み書き。

読込みは src/book.cpp と同じく局面キー（SFEN の盤・手番・持ち駒）ごとに
`指し手 予想応手 評価値 深さ 出現数` を集め、同じ局面が複数回現れたら候補を連結する（duplicates に記録）。
`# SHIDARE_MAX_PLY n` は最後のものが有効。エンジンが読み飛ばす不正な行は、検証用のここではエラーにする。
"""
from dataclasses import dataclass, field

from .usi import key

ENTRY_FIELDS = ('move', 'ponder', 'score', 'depth', 'count')


@dataclass
class BookText:
    entries: dict = field(default_factory=dict)        # 局面キー -> [(move, ponder, score, depth, count) の文字列]
    max_ply_headers: list = field(default_factory=list)
    duplicates: list = field(default_factory=list)

    @property
    def max_ply(self):
        return self.max_ply_headers[-1] if self.max_ply_headers else 0


def read_book(path):
    book, current = BookText(), None
    for line in path.read_text().splitlines():
        if line.startswith('# SHIDARE_MAX_PLY '):
            book.max_ply_headers.append(int(line.split()[-1]))
        elif line.startswith('sfen '):
            current = key(line[5:])
            if current in book.entries:
                book.duplicates.append(current)
            book.entries.setdefault(current, [])
        elif line and not line.startswith('#'):
            fields = tuple(line.split())
            if current is None or len(fields) != len(ENTRY_FIELDS):
                raise ValueError(f'Invalid book record: {line!r}')
            book.entries[current].append(fields)
    return book


def write_book(positions, max_ply):
    """positions: [{'sfen', 'entries': [{move, ponder, score, depth, count}]}] -> ASCII の定跡テキスト。"""
    text = ['#YANEURAOU-DB2016 1.00', '# Shidare opening book; see adjacent .json report',
            f'# SHIDARE_MAX_PLY {max_ply}', f'# NOE:{len(positions)}']
    for position in positions:
        text.append('sfen ' + position['sfen'])
        text.extend(' '.join(str(entry[name]) for name in ENTRY_FIELDS) for entry in position['entries'])
    return ('\n'.join(text) + '\n').encode('ascii')
