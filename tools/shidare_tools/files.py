"""ファイルのハッシュ、原子的な書き込み、JSON、凍結した設定（manifest）の扱い。"""
import hashlib
import json
from pathlib import Path


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def frozen_manifest(path, config):
    if path.exists() and read_json(path) != config:
        raise ValueError(f'Configuration differs from frozen manifest: {path}')
    write_json(path, config)


def option_files(options):
    paths = {Path(value).resolve() for value in options.values() if Path(value).is_file()}
    directory = Path(options.get('EvalDir', '.')).expanduser().resolve()
    if 'EvalDir' in options and directory.is_dir():
        paths.update(p.resolve() for p in directory.rglob('*') if p.is_file()
                     and (p.suffix in ('.bin', '.nnue', '.onnx') or p.name == 'eval'))
    if options.get('EvalFile'):
        file = Path(options['EvalFile'])
        file = file if file.is_absolute() else directory / file
        if file.is_file():
            paths.add(file.resolve())
    return {str(path): digest_file(path) for path in sorted(paths)}
