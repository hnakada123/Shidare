#!/usr/bin/env python3
"""採用中のNNUEモデルをGitHubのモデル用リリースからwork/models/に取得し、SHA-256で検証する。

NNUEモデルは1ファイル100 MBを超えてGitに入らないため、採用したモデルはタグ nnue-<世代> の
プレリリースに置き、名前とSHA-256をtools/nnue_models.jsonに記録している。標準出力には
取得した.nnueのパスだけを出すので、package_release.pyの--eval-fileにそのまま渡せる。
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

from shidare_tools.files import digest_file

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'tools' / 'nnue_models.json'


def download(url, destination, sha256):
    """urlをdestinationに保存する。SHA-256が一致したときだけ置き、途中のファイルは残さない。"""
    temporary = destination.with_name(destination.name + '.part')
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(temporary, 'wb') as output:
            total = int(response.headers.get('Content-Length') or 0)
            done = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                digest.update(chunk)
                output.write(chunk)
                done += len(chunk)
                if total > 8 * 1024 * 1024:  # 大きなファイルだけ、止まって見えないよう進み具合を出す
                    print(f'\r  {done / 2**20:.0f} / {total / 2**20:.0f} MiB', end='', file=sys.stderr, flush=True)
            if total > 8 * 1024 * 1024:
                print(file=sys.stderr)
        if digest.hexdigest() != sha256:
            raise ValueError(f'SHA-256 mismatch for {url}: expected {sha256}, got {digest.hexdigest()}')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def fetch(catalog_path, name, output_dir, force=False):
    """モデルnameのファイル（既定は採用中のモデル）をoutput_dirにそろえ、.nnueのパスを返す。"""
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    name = name or catalog['adopted']
    if name not in catalog['models']:
        raise ValueError(f'Unknown model {name!r}; known: {", ".join(sorted(catalog["models"]))}')
    model = catalog['models'][name]
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, sha256 in model['files'].items():
        destination = output_dir / filename
        if destination.is_file():
            if digest_file(destination) == sha256:
                print(f'up to date: {destination}', file=sys.stderr)
                continue
            if not force:
                raise ValueError(f'{destination} exists with a different SHA-256; move it away or pass --force')
        url = model['release_url'] + filename
        print(f'downloading {url}', file=sys.stderr)
        download(url, destination, sha256)
    return output_dir / next(filename for filename in model['files'] if filename.endswith('.nnue'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', help='model name in tools/nnue_models.json (default: the adopted model)')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'work' / 'models')
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--force', action='store_true', help='replace local files whose SHA-256 differs')
    args = parser.parse_args()
    try:
        print(fetch(args.catalog, args.name, args.output_dir, args.force))
    except (OSError, ValueError) as error:
        sys.exit(f'fetch_model: {error}')
