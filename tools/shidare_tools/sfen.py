"""純 Python の SFEN 検査付き解析と正規化局面キー。標準ライブラリのみ。"""
from dataclasses import dataclass
import hashlib
import json

PIECES = 'PLNSGBRK'
PROMOTED = {'P': 7, 'L': 8, 'N': 9, 'S': 10, 'B': 11, 'R': 12}
HAND_LIMITS = (18, 4, 4, 4, 4, 2, 2)
# エンジンの set_sfen と同じ手数の上限（src/rules.h の kMaxSfenMoveNumber）。
MAX_SFEN_MOVE_NUMBER = 1_000_000


@dataclass(frozen=True)
class Position:
    """board は (手番 0=先手/1=後手, 駒種, 升 0..80) の盤面走査順、kings は各玉の升（なければ None）。

    駒種は PIECES の位置（成駒は PROMOTED）、hands は各手番の 7 種の枚数。
    """
    board: tuple
    kings: tuple
    hands: tuple
    side: str

    def king_square(self, side):
        """side（0/1 または 'b'/'w'）の玉の升 0..80（なければ None）。"""
        index = (0 if side == 'b' else 1) if isinstance(side, str) else int(side)
        return self.kings[index]

    def piece_at(self, row, col):
        """(row, col) にある駒の (手番 0/1, 駒種 0..12 または 'K')、空なら None。"""
        square = row * 9 + col
        for owner, king_sq in enumerate(self.kings):
            if king_sq == square:
                return owner, 'K'
        for owner, kind, sq in self.board:
            if sq == square:
                return owner, kind
        return None

    def is_occupied(self, row, col):
        return self.piece_at(row, col) is not None


def square_to_usi(square):
    """0..80（row*9+col, 9a=0 .. 1i=80）を USI 升表記（例: '5a'）へ変換する。"""
    row, col = divmod(square, 9)
    return f'{9 - col}{chr(ord("a") + row)}'


def parse_sfen(sfen):
    if '\n' in sfen or '\r' in sfen:
        raise ValueError('SFEN must be a single line')
    fields = sfen.split()
    if len(fields) != 4 or fields[1] not in ('b', 'w'):
        raise ValueError('Invalid SFEN fields')
    if not (fields[3].isascii() and fields[3].isdigit()) or not 1 <= int(fields[3]) <= MAX_SFEN_MOVE_NUMBER:
        raise ValueError('Invalid SFEN move number')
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
    return Position(tuple(board), tuple(kings), tuple(map(tuple, hands)), fields[1])


def position_key(position, mirror=True):
    """局面の SHA-256（bytes）。手数、持ち駒の順序、空き升の書き方を無視する。

    mirror=True は左右反転した局面と同じキー（NNUE 学習の重複除去・検証漏れ防止）。
    position は SFEN 文字列か Position。
    """
    if isinstance(position, str):
        position = parse_sfen(position)
    # 旧 nnue_data.features(with_key=True) と同じ JSON 表現（キャッシュ・重複除去の互換）。
    board = [list(piece) for piece in position.board]
    hands = [list(hand) for hand in position.hands]
    canonical = json.dumps((board, list(position.kings), hands, position.side), separators=(',', ':'))
    if mirror:
        def reflect(square):
            return square // 9 * 9 + 8 - square % 9
        mirrored_board = sorted(([s, k, reflect(q)] for s, k, q in position.board), key=lambda p: p[2])
        mirrored_kings = [None if q is None else reflect(q) for q in position.kings]
        canonical = min(canonical, json.dumps((mirrored_board, mirrored_kings, hands, position.side),
                                              separators=(',', ':')))
    return hashlib.sha256(canonical.encode()).digest()
