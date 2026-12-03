#!/usr/bin/env python3
"""採用モデルの取得（tools/fetch_model.py）を、file:// の URL を使って通信なしで検証する。"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tool_imports import ROOT
import fetch_model


def _quiet():
    """fetch_model が標準エラーに出す進行状況を、テストの出力に混ぜない。"""
    return contextlib.redirect_stderr(io.StringIO())


class FetchModelTests(unittest.TestCase):
    def test_download_verify_and_keep_local_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / 'release'
            release.mkdir()
            (release / 'm.nnue').write_bytes(b'nnue bytes')
            (release / 'm.json').write_bytes(b'{}\n')
            catalog = root / 'catalog.json'
            catalog.write_text(json.dumps({'adopted': 'm', 'models': {'m': {
                'release_url': release.as_uri() + '/',
                'files': {'m.nnue': hashlib.sha256(b'nnue bytes').hexdigest(),
                          'm.json': hashlib.sha256(b'{}\n').hexdigest()}}}}))
            models = root / 'models'
            with _quiet():
                path = fetch_model.fetch(catalog, None, models)
            self.assertEqual(path, models / 'm.nnue')
            self.assertEqual(path.read_bytes(), b'nnue bytes')
            # 一致するファイルがあれば取得し直さない（リリース側のファイルがなくても成功する）。
            (release / 'm.nnue').unlink()
            with _quiet():
                self.assertEqual(fetch_model.fetch(catalog, None, models), path)
            # 手元のファイルが記録と違えば、--force なしでは置き換えない。
            path.write_bytes(b'edited')
            with _quiet(), self.assertRaisesRegex(ValueError, 'different SHA-256'):
                fetch_model.fetch(catalog, None, models)
            # 取得したものが記録と違えば置かず、途中のファイルも残さない。
            (release / 'm.nnue').write_bytes(b'tampered')
            with _quiet(), self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                fetch_model.fetch(catalog, None, models, force=True)
            self.assertEqual(path.read_bytes(), b'edited')
            self.assertEqual(sorted(p.name for p in models.iterdir()), ['m.json', 'm.nnue'])
            with self.assertRaisesRegex(ValueError, 'Unknown model'):
                fetch_model.fetch(catalog, 'other', models)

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
