#!/usr/bin/env python3
"""採用モデルの取得（tools/fetch_model.py）を、疑似 HTTPS オープナーで通信なしで検証する。"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import urllib.parse
import urllib.request

from tool_imports import ROOT
import fetch_model


def _quiet():
    """fetch_model が標準エラーに出す進行状況を、テストの出力に混ぜない。"""
    return contextlib.redirect_stderr(io.StringIO())


class _FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, headers: dict | None = None):
        super().__init__(data)
        self.headers = headers if headers is not None else {'Content-Length': str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class _FakeHttpsOpener:
    """https://example.invalid/release/<name> をローカルディレクトリから返すテスト用オープナー。"""

    def __init__(self, base_url: str, root: Path, *, omit_content_length: bool = False):
        self.base_url = base_url
        self.root = root
        self.omit_content_length = omit_content_length

    def open(self, url, timeout=60):
        if not url.startswith(self.base_url):
            raise ValueError(f'Unexpected URL: {url}')
        name = urllib.parse.unquote(url[len(self.base_url):])
        data = (self.root / name).read_bytes()
        headers = {} if self.omit_content_length else {'Content-Length': str(len(data))}
        return _FakeResponse(data, headers=headers)


class FetchModelTests(unittest.TestCase):
    def test_download_verify_and_keep_local_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / 'release'
            release.mkdir()
            (release / 'm.nnue').write_bytes(b'nnue bytes')
            (release / 'm.json').write_bytes(b'{}\n')
            base_url = 'https://example.invalid/releases/m/'
            opener = _FakeHttpsOpener(base_url, release)
            catalog = root / 'catalog.json'
            catalog.write_text(json.dumps({'adopted': 'm', 'models': {'m': {
                'release_url': base_url,
                'files': {'m.nnue': hashlib.sha256(b'nnue bytes').hexdigest(),
                          'm.json': hashlib.sha256(b'{}\n').hexdigest()}}}}))
            models = root / 'models'
            with _quiet():
                path = fetch_model.fetch(catalog, None, models, opener=opener)
            self.assertEqual(path, (models / 'm.nnue').resolve())
            self.assertEqual(path.read_bytes(), b'nnue bytes')
            # 一致するファイルがあれば取得し直さない（リリース側のファイルがなくても成功する）。
            (release / 'm.nnue').unlink()
            with _quiet():
                self.assertEqual(fetch_model.fetch(catalog, None, models, opener=opener), path)
            # 手元のファイルが記録と違えば、--force なしでは置き換えない。
            path.write_bytes(b'edited')
            with _quiet(), self.assertRaisesRegex(ValueError, 'different SHA-256'):
                fetch_model.fetch(catalog, None, models, opener=opener)
            # 取得したものが記録と違えば置かず、途中のファイルも残さない。
            (release / 'm.nnue').write_bytes(b'tampered')
            with _quiet(), self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                fetch_model.fetch(catalog, None, models, force=True, opener=opener)
            self.assertEqual(path.read_bytes(), b'edited')
            self.assertEqual(sorted(p.name for p in models.iterdir()), ['m.json', 'm.nnue'])
            with self.assertRaisesRegex(ValueError, 'Unknown model'):
                fetch_model.fetch(catalog, 'other', models, opener=opener)

    def test_security_rejects_unsafe_urls_redirects_paths_and_limits(self):
        good_sha = hashlib.sha256(b'payload').hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / 'release'
            release.mkdir()
            (release / 'ok.nnue').write_bytes(b'payload')
            models = root / 'models'
            catalog = root / 'catalog.json'

            # file:// や http:// など https:// 以外のスキームを拒否する。
            for bad_url in (release.as_uri() + '/', 'http://example.invalid/releases/m/',
                            'ftp://example.invalid/releases/m/', 'data:text/plain,'):
                catalog.write_text(json.dumps({'adopted': 'm', 'models': {'m': {
                    'release_url': bad_url, 'files': {'ok.nnue': good_sha}}}}))
                with self.assertRaisesRegex(ValueError, r'Only https://'):
                    fetch_model.fetch(catalog, None, models)

            # HTTPS から HTTP / file:// へのリダイレクトダウングレードを拒否する。
            handler = fetch_model._HttpsOnlyRedirectHandler()
            req = urllib.request.Request('https://example.invalid/releases/m/ok.nnue')
            for target in ('http://example.invalid/ok.nnue', 'file:///etc/passwd'):
                with self.assertRaisesRegex(ValueError, r'Only https://'):
                    handler.redirect_request(req, None, 302, 'Found', {}, target)

            # パストラバーサルや絶対パス、区切り文字を含むファイル名を拒否する。
            base_url = 'https://example.invalid/releases/m/'
            opener = _FakeHttpsOpener(base_url, release)
            for bad_name in ('../escape.nnue', '/tmp/escape.nnue', 'sub/ok.nnue',
                             'sub\\ok.nnue', '..', 'ok\x00.nnue'):
                catalog.write_text(json.dumps({'adopted': 'm', 'models': {'m': {
                    'release_url': base_url, 'files': {bad_name: good_sha}}}}))
                with self.assertRaisesRegex(ValueError, 'Unsafe filename'):
                    fetch_model.fetch(catalog, None, models, opener=opener)

            # 不正な SHA-256 形式を拒否する。
            catalog.write_text(json.dumps({'adopted': 'm', 'models': {'m': {
                'release_url': base_url, 'files': {'ok.nnue': 'not-a-sha256'}}}}))
            with self.assertRaisesRegex(ValueError, 'Invalid SHA-256'):
                fetch_model.fetch(catalog, None, models, opener=opener)

            # Content-Length あり／なしの両方でサイズ上限超過を拒否し、一時ファイルを残さない。
            big = b'x' * 64
            (release / 'big.nnue').write_bytes(big)
            catalog.write_text(json.dumps({'adopted': 'm', 'models': {'m': {
                'release_url': base_url, 'files': {'big.nnue': hashlib.sha256(big).hexdigest()}}}}))
            for omit_cl in (False, True):
                stream_opener = _FakeHttpsOpener(base_url, release, omit_content_length=omit_cl)
                with _quiet(), self.assertRaisesRegex(ValueError, 'size limit|exceeds limit'):
                    fetch_model.fetch(catalog, None, models, max_bytes=32, opener=stream_opener)
                self.assertEqual(list(models.iterdir()), [])

            # 出力先のシンボリックリンク経由の上書きを拒否する（POSIX）。
            if os.name != 'nt':
                outside = root / 'outside.txt'
                outside.write_text('keep')
                link = models / 'ok.nnue'
                link.symlink_to(outside)
                catalog.write_text(json.dumps({'adopted': 'm', 'models': {'m': {
                    'release_url': base_url, 'files': {'ok.nnue': good_sha}}}}))
                with self.assertRaisesRegex(ValueError, 'symlink'):
                    fetch_model.fetch(catalog, None, models, force=True, opener=opener)
                self.assertEqual(outside.read_text(), 'keep')

    def test_catalog_records_downloadable_models(self):
        catalog = json.loads((ROOT / 'tools' / 'nnue_models.json').read_text(encoding='utf-8'))
        self.assertIn(catalog['adopted'], catalog['models'])
        for name, model in catalog['models'].items():
            self.assertRegex(model['release_url'], r'^https://github\.com/.+/releases/download/nnue-[^/]+/$', name)
            self.assertEqual(sum(filename.endswith('.nnue') for filename in model['files']), 1, name)
            for sha256 in model['files'].values():
                self.assertRegex(sha256, '^[0-9a-f]{64}$')


if __name__ == '__main__':
    unittest.main()
