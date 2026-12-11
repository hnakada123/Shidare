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
import re
import sys
import urllib.parse
import urllib.request

from shidare_tools.files import atomic_temp_path, digest_file

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'tools' / 'nnue_models.json'
MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTPS 以外（http:// や file:// 等）へのリダイレクトを拒否する。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_https_url(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _validate_https_url(url):
    if not isinstance(url, str):
        raise ValueError(f'Invalid URL: {url!r}')
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != 'https' or not parsed.netloc:
        raise ValueError(f'Only https:// URLs are allowed: {url!r}')
    return url


def _validate_sha256(sha256):
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ValueError(f'Invalid SHA-256 digest in catalog: {sha256!r}')
    return sha256


def _validate_destination(output_dir, filename):
    if (not isinstance(filename, str) or not filename or filename in ('.', '..')
            or '/' in filename or '\\' in filename or '\x00' in filename
            or Path(filename).name != filename):
        raise ValueError(f'Unsafe filename in catalog: {filename!r}')
    root = output_dir.resolve()
    raw_destination = root / filename
    if raw_destination.is_symlink():
        raise ValueError(f'Refusing to write through symlink: {raw_destination}')
    destination = raw_destination.resolve()
    if destination.parent != root:
        raise ValueError(f'Catalog filename escapes output directory: {filename!r}')
    return destination


def _build_https_opener():
    # FileHandler / HTTPHandler / FTPHandler / DataHandler を含めず HTTPS 専用にする。
    opener = urllib.request.OpenerDirector()
    https_proxies = {k: v for k, v in urllib.request.getproxies().items() if k.lower() == 'https'}
    if https_proxies:
        opener.add_handler(urllib.request.ProxyHandler(https_proxies))
    opener.add_handler(urllib.request.HTTPSHandler())
    opener.add_handler(_HttpsOnlyRedirectHandler())
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    opener.add_handler(urllib.request.UnknownHandler())
    return opener


def download(url, destination, sha256, *, max_bytes=MAX_DOWNLOAD_BYTES, opener=None):
    """urlをdestinationに保存する。SHA-256が一致したときだけ置き、途中のファイルは残さない。"""
    _validate_https_url(url)
    _validate_sha256(sha256)
    if max_bytes <= 0:
        raise ValueError(f'max_bytes must be positive: {max_bytes}')
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError(f'Refusing to replace symlink: {destination}')

    active_opener = opener if opener is not None else _build_https_opener()
    digest = hashlib.sha256()
    with atomic_temp_path(destination) as temporary:
        with active_opener.open(url, timeout=60) as response, open(temporary, 'wb') as output:
            raw_length = response.headers.get('Content-Length') if response.headers else None
            total = 0
            if raw_length is not None:
                try:
                    total = int(raw_length)
                except ValueError as error:
                    raise ValueError(f'Invalid Content-Length header {raw_length!r} for {url}') from error
                if total < 0 or total > max_bytes:
                    raise ValueError(f'Download size {total} exceeds limit ({max_bytes} bytes) for {url}')
            done = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                done += len(chunk)
                if done > max_bytes:
                    raise ValueError(f'Download exceeded size limit ({max_bytes} bytes) for {url}')
                digest.update(chunk)
                output.write(chunk)
                if total > 8 * 1024 * 1024:  # 大きなファイルだけ、止まって見えないよう進み具合を出す
                    print(f'\r  {done / 2**20:.0f} / {total / 2**20:.0f} MiB', end='', file=sys.stderr, flush=True)
            if total > 8 * 1024 * 1024:
                print(file=sys.stderr)
        if digest.hexdigest() != sha256:
            raise ValueError(f'SHA-256 mismatch for {url}: expected {sha256}, got {digest.hexdigest()}')


def fetch(catalog_path, name, output_dir, force=False, *, max_bytes=MAX_DOWNLOAD_BYTES, opener=None):
    """モデルnameのファイル（既定は採用中のモデル）をoutput_dirにそろえ、.nnueのパスを返す。"""
    catalog = json.loads(Path(catalog_path).read_text(encoding='utf-8'))
    name = name or catalog['adopted']
    if name not in catalog['models']:
        raise ValueError(f'Unknown model {name!r}; known: {", ".join(sorted(catalog["models"]))}')
    model = catalog['models'][name]
    release_url = _validate_https_url(model['release_url'])
    if not release_url.endswith('/'):
        raise ValueError(f'release_url must end with "/": {release_url!r}')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = []
    for filename, sha256 in model['files'].items():
        destination = _validate_destination(output_dir, filename)
        _validate_sha256(sha256)
        destinations.append((filename, destination, sha256))
    for filename, destination, sha256 in destinations:
        if destination.is_file():
            if digest_file(destination) == sha256:
                print(f'up to date: {destination}', file=sys.stderr)
                continue
            if not force:
                raise ValueError(f'{destination} exists with a different SHA-256; move it away or pass --force')
        url = release_url + urllib.parse.quote(filename, safe='-_.~')
        print(f'downloading {url}', file=sys.stderr)
        download(url, destination, sha256, max_bytes=max_bytes, opener=opener)
    nnue_paths = [destination for filename, destination, _ in destinations if filename.endswith('.nnue')]
    if len(nnue_paths) != 1:
        raise ValueError(f'Expected exactly one .nnue file in model {name!r}, found {len(nnue_paths)}')
    return nnue_paths[0]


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
