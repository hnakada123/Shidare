#!/usr/bin/env python3
"""配置確認用ZIPまたは配布用ZIPを作り、同梱物のハッシュを記録する。"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import zipfile

from shidare_tools.files import digest_file, read_json

ROOT = Path(__file__).resolve().parents[1]


def build_package(args):
    engine_hash = digest_file(args.engine)
    version = subprocess.run([str(args.engine.resolve()), '--version'], check=True,
                             capture_output=True, text=True).stdout.strip()
    match = re.fullmatch(r'Shidare (\d+\.\d+\.\d+)', version)
    if not match:
        raise ValueError(f'Unexpected engine version: {version!r}')
    contents = {('shidare.exe' if args.engine.suffix.lower() == '.exe' else 'shidare'): args.engine}
    eval_file = getattr(args, 'eval_file', None)
    if eval_file:
        if not eval_file.is_file():
            raise FileNotFoundError(f'EvalFile not found: {eval_file}')
        contents['eval/shidare.nnue'] = eval_file
    if (ROOT / 'README.md').is_file():
        contents['README.md'] = ROOT / 'README.md'
        # README 冒頭の <picture> が相対パスで参照するバナーを、同じ位置関係で同梱する。
        for banner in sorted((ROOT / 'assets' / 'banner').glob('*')):
            if banner.is_file():
                contents[f'assets/banner/{banner.name}'] = banner
    if (ROOT / 'LICENSE').is_file():
        contents['LICENSE'] = ROOT / 'LICENSE'
    metadata, permission = None, None
    confirmed = False
    if args.book:
        metadata = read_json(args.book.with_suffix('.json'))
        if digest_file(args.book) != metadata['book_sha256']:
            raise ValueError('Book differs from its generation report')
        permission = read_json(args.redistribution)
        if permission['source_archive_sha256'] != metadata['source_archive_sha256']:
            raise ValueError('Redistribution review refers to a different source archive')
        confirmed = (permission['status'] == 'confirmed' and permission.get('release_book_ready') is True
                     and permission.get('permission_evidence_url') and permission.get('permission_text'))
        if args.purpose == 'release' and not confirmed:
            raise ValueError('Generated-book redistribution is unconfirmed; use --purpose preview for local layout verification')
        contents.update({'book/shidare_book.db': args.book,
                         'book/shidare_book.json': args.book.with_suffix('.json'),
                         'book/NOTICE.txt': args.notice,
                         'book/redistribution.json': args.redistribution})
    hashes = {name: digest_file(path) for name, path in sorted(contents.items())}
    payloads = {name: path.read_bytes() for name, path in contents.items()}
    if any(hashlib.sha256(payloads[name]).hexdigest() != sha for name, sha in hashes.items()):
        raise RuntimeError('Package input changed while reading')
    executable = 'shidare.exe' if args.engine.suffix.lower() == '.exe' else 'shidare'
    if hashes[executable] != engine_hash:
        raise RuntimeError('Engine changed while checking its version')
    if args.book and (json.loads(payloads['book/shidare_book.json']) != metadata or
                      json.loads(payloads['book/redistribution.json']) != permission or
                      hashes['book/shidare_book.db'] != metadata['book_sha256']):
        raise RuntimeError('Book or permission metadata changed while validating')
    usage = [version, f'{platform.system()} / {platform.machine()}', '',
             'ZIP全体を展開し、将棋GUIのUSIエンジン登録で同梱の実行ファイルを選んでください。']
    if eval_file:
        usage.extend(['実行ファイルとevalフォルダーの位置関係を保ってください。',
                      '同梱のNNUE評価関数（eval/shidare.nnue）は起動時に自動で読み込まれます。'])
    if args.book:
        usage.extend(['実行ファイルとbookフォルダーの位置関係を保ってください。',
                      '標準設定（USI_OwnBook=true、BookDir=book、BookFile=shidare_book.db）で定跡を読み込みます。',
                      '出典と配布条件はbook/NOTICE.txtおよびbook/redistribution.jsonを参照してください。'])
    else:
        usage.append('このZIPに定跡は含まれていません。定跡を使う場合は、GUIからBookDirとBookFileを指定してください。')
    if args.purpose == 'preview':
        usage.append('このZIPはローカルの配置確認用です。公開用の配布条件確認を完了したことを示すものではありません。')
    payloads['USAGE.txt'] = ('\n'.join(usage) + '\n').encode('utf-8')
    hashes['USAGE.txt'] = hashlib.sha256(payloads['USAGE.txt']).hexdigest()
    report = {'schema_version': 1, 'engine_version': version, 'purpose': args.purpose,
              'platform': platform.system(), 'machine': platform.machine(),
              'eval_included': eval_file is not None,
              'book_included': args.book is not None,
              'book_redistribution_confirmed': bool(confirmed),
              'files': hashes,
              'instructions': 'Extract the entire directory. Keep eval/ and book/ next to the executable. Select that executable in the USI GUI.'}
    label = f'shidare-{match[1]}-{platform.system().lower()}-{platform.machine()}-{args.purpose}'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + '.tmp')
    payloads['manifest.json'] = (json.dumps(report, ensure_ascii=False, indent=2) + '\n').encode()
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(payloads.items()):
            item = zipfile.ZipInfo(f'{label}/{name}', (1980, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = (0o100755 if name in ('shidare', 'shidare.exe') else 0o100644) << 16
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, data)
    temp.replace(args.output)
    print(json.dumps({'output': str(args.output), 'sha256': digest_file(args.output), **report}, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    parser.add_argument('--eval-file', type=Path)
    parser.add_argument('--book', type=Path)
    parser.add_argument('--redistribution', type=Path, default=ROOT / 'book/redistribution.json')
    parser.add_argument('--notice', type=Path, default=ROOT / 'book/NOTICE.txt')
    parser.add_argument('--purpose', choices=('preview', 'release'), default='release')
    parser.add_argument('--output', type=Path, required=True)
    build_package(parser.parse_args())
