"""argparse 用の値の検査と USI オプション列（Name=Value）の共通パーサ。"""
import argparse
from pathlib import Path


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def non_negative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('must be >= 0')
    return number


def parse_usi_options(values, *, forbidden=(), strip=False, reject_duplicates=False,
                      resolve_files=False, allow_empty_value=True):
    """'Name=Value' の反復から {Name: Value} 辞書を作る。改行・NUL を含む入力は ValueError。"""
    forbidden_set = frozenset(forbidden)
    result = {}
    for raw in values or ():
        if not isinstance(raw, str) or '=' not in raw or any(ch in raw for ch in '\r\n\0'):
            raise ValueError(f'USI options must be single-line Name=Value: {raw!r}')
        name, setting = raw.split('=', 1)
        if strip:
            name, setting = name.strip(), setting.strip()
        if not name or (not allow_empty_value and not setting):
            raise ValueError(f'Empty USI option name or value: {raw!r}')
        if name in forbidden_set:
            raise ValueError(f'Forbidden or runner-controlled USI option: {name}')
        if reject_duplicates and name in result:
            raise ValueError(f'Duplicate USI option: {name}')
        if resolve_files:
            path = Path(setting).expanduser()
            if path.is_file():
                setting = str(path.resolve())
        result[name] = setting
    return result
