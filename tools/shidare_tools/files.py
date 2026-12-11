"""ファイルのハッシュ、原子的な書き込み、JSON、凍結した設定（manifest）の扱い。"""
import ast
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

TOOLS = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS.parent

_PATH_OPTION_NAMES = frozenset({
    'evalfile', 'evaldir', 'bookfile', 'bookdir', 'nnuefile',
    'weightsfile', 'modelfile', 'syzygypath', 'openingbook', 'fvfile',
})
_PATH_OPTION_SUFFIXES = ('file', 'dir', 'path', 'book', 'nnue', 'model', 'weights')


@contextmanager
def connect_database(path, **kwargs):
    """sqlite3 の接続。抜けるときにコミット（例外ならロールバック）し、接続を閉じる。

    sqlite3.Connection の with はトランザクションを終えるだけで閉じない。開いたままのファイルは
    Windows では削除・置き換えできないので、一時ディレクトリの片付けや置き換えの前に必ず閉じる。
    """
    with closing(sqlite3.connect(path, **kwargs)) as db, db:
        yield db


def sqlite_readonly_uri(path):
    """SQLite の読み取り専用 file: URI を安全に構築する（?, #, % 等を RFC 8089 形式でエンコード）。"""
    return f'{Path(path).resolve().as_uri()}?mode=ro'


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value, compact=True):
    """JSON 値の SHA-256（キーは整列）。キャッシュ名・要求 ID に使う。

    compact=False は json.dumps 既定の区切り（', ' と ': '）。既存のキャッシュ ID を保つため、
    diagnose_book・build_book・match_book・generate_leaf_teacher はこちらを使う。
    """
    separators = (',', ':') if compact else None
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=separators).encode()).hexdigest()


@contextmanager
def atomic_temp_path(path):
    """対象ファイルと同じディレクトリに一意一時パスを確保し、正常終了時に os.replace() で置換する。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='wb', dir=target.parent, prefix=f'.{target.name}.', suffix='.tmp', delete=False
        ) as handle:
            tmp_path = Path(handle.name)
        yield tmp_path
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def atomic_write(path, data):
    """一意の一時ファイルに書き出してから os.replace() で原子的に置き換える。"""
    with atomic_temp_path(path) as tmp_path:
        tmp_path.write_bytes(data)


def atomic_write_text(path, text, encoding='utf-8'):
    atomic_write(path, text.encode(encoding))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def frozen_manifest(path, config):
    path = Path(path)
    if path.exists() and read_json(path) != config:
        raise ValueError(f'Configuration differs from frozen manifest: {path}')
    write_json(path, config)


@contextmanager
def output_lock(path):
    """出力ディレクトリの排他ロック。別プロセスが保持していれば待たずに RuntimeError。"""
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                if lock.tell() == 0:
                    lock.write('0'); lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(f'Another generator is using this output directory: {lock_path.parent}') from None
        yield


def _is_path_option(name):
    lowered = name.strip().lower()
    return lowered in _PATH_OPTION_NAMES or lowered.endswith(_PATH_OPTION_SUFFIXES)


def option_files(options):
    """既知のパス系 USI オプションが指す既存ファイルの {解決済みパス: sha256} を返す。"""
    paths = set()
    for name, value in options.items():
        if not _is_path_option(name) or not isinstance(value, str) or not value:
            continue
        candidate = Path(value).expanduser()
        if candidate.is_file():
            paths.add(candidate.resolve())
    directory = Path(options.get('EvalDir', '.')).expanduser().resolve()
    if 'EvalDir' in options and directory.is_dir():
        paths.update(p.resolve() for p in directory.rglob('*') if p.is_file()
                     and (p.suffix in ('.bin', '.nnue', '.onnx') or p.name == 'eval'))
    if options.get('EvalFile'):
        file = Path(options['EvalFile']).expanduser()
        file = file if file.is_absolute() else directory / file
        if file.is_file():
            paths.add(file.resolve())
    return {str(path): digest_file(path) for path in sorted(paths)}


def _module_file(name):
    base = TOOLS.joinpath(*name.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _imported_files(path):
    try:
        package = path.parent.relative_to(TOOLS).parts
    except ValueError:
        package = ()
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            prefix = package[:len(package) - node.level + 1] if node.level else ()
            base = '.'.join((*prefix, *([node.module] if node.module else [])))
            names = [base, *(f'{base}.{alias.name}' if base else alias.name for alias in node.names)]
        else:
            continue
        for name in filter(None, names):
            parts = name.split('.')
            for i in range(1, len(parts) + 1):
                found = _module_file('.'.join(parts[:i]))
                if found:
                    yield found


def normalize_source_key(path):
    """リポジトリ配下のパスはリポジトリ相対 POSIX パスへ、外部パスは解決済み絶対パスへ正規化する。"""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def resolve_source_path(path):
    """normalize_source_key() のキーまたは絶対パスを実ファイル Path へ戻す。"""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)


def code_fingerprint(*entries):
    """{正規化パス: sha256}: 入口スクリプトと、そこから静的に import される tools/ 配下の全モジュール。

    リポジトリ内のファイルはマシンに依存しない相対 POSIX パスをキーにする。
    関数内の遅延 import も含める。CLI 実行でもテストからの in-process 呼び出しでも同じ結果になるよう、
    sys.modules ではなくソースの AST から閉包を求める。
    """
    pending, seen = [Path(entry).resolve() for entry in entries], set()
    while pending:
        path = pending.pop()
        if path not in seen:
            seen.add(path)
            pending.extend(_imported_files(path))
    keyed = sorted((normalize_source_key(path), path) for path in seen)
    return {key: digest_file(path) for key, path in keyed}


def digest_files(paths):
    """{解決済み絶対パス: sha256}。manifest の sources に使う。"""
    return {str(Path(path).resolve()): digest_file(path) for path in paths}


def changed_sources(sources):
    """凍結した {パス: sha256} のうち、現在の内容と一致しないパスの一覧。"""
    return [path for path, digest in sources.items() if digest_file(resolve_source_path(path)) != digest]
