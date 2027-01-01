#!/usr/bin/env python3
"""配置確認用ZIPまたは配布用ZIPを作り、同梱物のハッシュを記録する。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import zipfile

from shidare_tools.files import atomic_temp_path, digest_file, read_json

ROOT = Path(__file__).resolve().parents[1]
ARCHES = ('portable', 'avx2', 'native')
SYSTEM_NAMES = {'linux': 'Linux', 'windows': 'Windows', 'macos': 'macOS'}
ELF_MACHINES = {0x3E: 'x86_64', 0xB7: 'arm64'}
PE_MACHINES = {0x8664: 'x86_64', 0xAA64: 'arm64'}
MACHO_CPUS = {0x01000007: 'x86_64', 0x0100000C: 'arm64'}


def engine_target(engine):
    """実行ファイルのヘッダーから、対象のOS（linux/windows/macos）とCPU（x86_64/arm64/universal）を読む。

    ZIPを作るマシンではなく実行ファイル自体から決めるので、別のOS向けにビルドしたものでも名前を誤らない。
    """
    with open(engine, 'rb') as file:
        head = file.read(65536)
    if head[:4] == b'\x7fELF':
        # EI_CLASS=2（64ビット）、EI_OSABI は System V（0）か GNU/Linux（3）だけを Linux とみなす。
        if len(head) < 20 or head[4] != 2 or head[7] not in (0, 3):
            raise ValueError('Unsupported ELF executable (expected a 64-bit Linux binary)')
        machine = struct.unpack_from('<H' if head[5] == 1 else '>H', head, 18)[0]
        system, cpu = 'linux', ELF_MACHINES.get(machine)
    elif head[:2] == b'MZ' and len(head) >= 0x40:
        offset = struct.unpack_from('<I', head, 0x3C)[0]
        if offset + 6 > len(head) or head[offset:offset + 4] != b'PE\0\0':
            raise ValueError('Unsupported Windows executable (no PE header)')
        machine = struct.unpack_from('<H', head, offset + 4)[0]
        system, cpu = 'windows', PE_MACHINES.get(machine)
    elif head[:4] == b'\xcf\xfa\xed\xfe':  # 64ビットの Mach-O（リトルエンディアン）
        if len(head) < 8:
            raise ValueError('Truncated Mach-O executable header')
        machine = struct.unpack_from('<I', head, 4)[0]
        system, cpu = 'macos', MACHO_CPUS.get(machine)
    elif head[:4] == b'\xca\xfe\xba\xbe':  # 複数CPU向けをまとめた Mach-O（universal）
        if len(head) < 8:
            raise ValueError('Truncated universal Mach-O executable header')
        count = struct.unpack_from('>I', head, 4)[0]
        if count == 0 or count > 64 or 8 + 20 * count > len(head):
            raise ValueError('Unsupported CPU in universal Mach-O executable')
        cpus = {MACHO_CPUS.get(struct.unpack_from('>I', head, 8 + 20 * i)[0]) for i in range(count)}
        if None in cpus or not cpus:
            raise ValueError('Unsupported CPU in universal Mach-O executable')
        machine = 0
        system, cpu = 'macos', ('universal' if len(cpus) > 1 else cpus.pop())
    else:
        raise ValueError(f'Unknown executable format: {engine}')
    if cpu is None:
        raise ValueError(f'Unsupported CPU in {SYSTEM_NAMES[system]} executable header: 0x{machine:x}')
    return system, cpu


def configured_arch(engine):
    """実行ファイルを作ったCMakeビルドのSHIDARE_ARCHを返す。ビルドディレクトリの外にあればNone。"""
    directory = engine.resolve().parent
    # Visual Studio などの複数構成ビルドでは、実行ファイルが build/Release/ に置かれる。
    for candidate in (directory, directory.parent):
        cache = candidate / 'CMakeCache.txt'
        if cache.is_file():
            for line in cache.read_text(encoding='utf-8', errors='replace').splitlines():
                if line.startswith('SHIDARE_ARCH:'):
                    return line.split('=', 1)[1].strip()
            return None
    return None


def resolve_arch(args):
    """同梱する実行ファイルのビルド種別（avx2/portable）を決め、配布してよいか確かめる。"""
    requested = getattr(args, 'arch', None)
    built = configured_arch(args.engine)
    if built and built not in ARCHES:
        raise ValueError(f'Unknown SHIDARE_ARCH={built} in the engine build (expected one of {", ".join(ARCHES)})')
    if requested and built and requested != built:
        raise ValueError(f'--arch {requested} differs from SHIDARE_ARCH={built} of the engine build')
    arch = requested or built
    if args.purpose == 'release':
        if not arch:
            raise ValueError('Cannot tell the SHIDARE_ARCH of the engine; pass --arch')
        if arch == 'native':
            raise ValueError('SHIDARE_ARCH=native builds may not run on other CPUs; release portable or avx2 builds')
    return arch


def arch_usage(arch, cpu):
    """USAGE.txtで、どのCPU向けのビルドかを説明する行。"""
    if arch == 'avx2':
        return ['AVX2版です。AVX2に対応していないCPUでは起動できません。その場合はportable版を使ってください。']
    if arch == 'portable':
        if cpu == 'x86_64':
            return ['portable版です。どのx86_64のCPUでも動き、AVX2対応CPUではNNUEの計算にAVX2を使います。'
                    'AVX2対応CPUでは、avx2版のほうがもう少し速くなります。']
        return ['portable版です。特定のCPU拡張命令を使わずにビルドしています。']
    if arch == 'native':
        return ['ビルドしたPC専用の最適化（native）を使っています。ほかのPCでは起動できないことがあります。']
    return []


def system_usage(system):
    """USAGE.txtで、OSごとに必要な手順を説明する行。"""
    if system == 'macos':
        return ['macOSで「開発元を検証できない」などと表示されて起動できない場合は、ターミナルで'
                ' xattr -dr com.apple.quarantine <展開したフォルダー> を実行してから、もう一度GUIに登録してください。']
    return []


def build_package(args):
    arch = resolve_arch(args)
    system, cpu = engine_target(args.engine)
    engine_hash = digest_file(args.engine)
    try:
        version = subprocess.run([str(args.engine.resolve()), '--version'], check=True,
                                 capture_output=True, text=True, encoding='utf-8', timeout=30).stdout.strip()
    except OSError as error:
        raise RuntimeError(f'Cannot run the {SYSTEM_NAMES[system]} {cpu} engine here to read its version; '
                           f'package it on {SYSTEM_NAMES[system]}') from error
    match = re.fullmatch(r'Shidare (\d+\.\d+\.\d+)', version)
    if not match:
        raise ValueError(f'Unexpected engine version: {version!r}')
    executable = 'shidare.exe' if system == 'windows' else 'shidare'
    contents = {executable: args.engine}
    eval_file = getattr(args, 'eval_file', None)
    if eval_file:
        if not eval_file.is_file():
            raise FileNotFoundError(f'EvalFile not found: {eval_file} (work/ is not in Git; '
                                    'run tools/fetch_model.py to download the adopted model into work/models/)')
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
        if metadata.get('source_type') == 'self-search':
            if permission.get('source_type') != 'self-search':
                raise ValueError('Redistribution review source_type does not match self-search book')
            if permission.get('book_sha256') != metadata['book_sha256']:
                raise ValueError('Redistribution review refers to a different self-search book')
            if (permission.get('engine_sha256') != metadata.get('engine_sha256') or
                    permission.get('eval_sha256') != metadata.get('eval_sha256')):
                raise ValueError('Redistribution review refers to a different generator engine or eval')
        elif permission['source_archive_sha256'] != metadata['source_archive_sha256']:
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
    if hashes[executable] != engine_hash:
        raise RuntimeError('Engine changed while checking its version')
    # リポジトリから同梱するテキストは、v<版> タグのファイルと同じバイト列で配る。Windows の core.autocrlf で
    # CRLF に変わった作業ツリーから作るとタグと一致しないので、ZIP を作らずに止める（.gitattributes 参照）。
    crlf = [name for name in sorted(payloads)
            if (name in ('README.md', 'LICENSE') or (name.startswith('assets/banner/') and name.endswith('.svg')))
            and b'\r\n' in payloads[name]]
    if crlf:
        raise ValueError(f'CRLF line endings in {", ".join(crlf)}, so the ZIP would not match the tagged source; '
                         'with no uncommitted changes, check them out again with LF: '
                         'git rm -r --cached -q . then git reset --hard -q')
    if args.book and (json.loads(payloads['book/shidare_book.json']) != metadata or
                      json.loads(payloads['book/redistribution.json']) != permission or
                      hashes['book/shidare_book.db'] != metadata['book_sha256']):
        raise RuntimeError('Book or permission metadata changed while validating')
    target = ' / '.join([SYSTEM_NAMES[system], cpu] + ([arch] if arch else []))
    usage = [version, target, '',
             'ZIP全体を展開し、将棋GUIのUSIエンジン登録で同梱の実行ファイルを選んでください。']
    usage.extend(arch_usage(arch, cpu))
    usage.extend(system_usage(system))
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
              'platform': system, 'machine': cpu, 'arch': arch,
              'eval_included': eval_file is not None,
              'book_included': args.book is not None,
              'book_redistribution_confirmed': bool(confirmed),
              'files': hashes,
              'instructions': 'Extract the entire directory. Keep eval/ and book/ next to the executable. Select that executable in the USI GUI.'}
    # 展開先のフォルダー名。avx2版とportable版を同じ場所に展開しても混ざらないよう、ビルド種別を入れる。
    label = '-'.join(['shidare', match[1], system, cpu]
                     + ([arch] if arch else []) + (['preview'] if args.purpose == 'preview' else []))
    payloads['manifest.json'] = (json.dumps(report, ensure_ascii=False, indent=2) + '\n').encode()
    with atomic_temp_path(args.output) as temp:
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in sorted(payloads.items()):
                item = zipfile.ZipInfo(f'{label}/{name}', (1980, 1, 1, 0, 0, 0))
                item.create_system = 3
                item.external_attr = (0o100755 if name == executable else 0o100644) << 16
                item.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(item, data)
    print(json.dumps({'output': str(args.output), 'sha256': digest_file(args.output), **report}, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    parser.add_argument('--arch', choices=ARCHES,
                        help='engine build type; read from CMakeCache.txt next to the engine when omitted')
    parser.add_argument('--eval-file', type=Path)
    parser.add_argument('--book', type=Path)
    parser.add_argument('--redistribution', type=Path, default=ROOT / 'book/redistribution.json')
    parser.add_argument('--notice', type=Path, default=ROOT / 'book/NOTICE.txt')
    parser.add_argument('--purpose', choices=('preview', 'release'), default='release')
    parser.add_argument('--output', type=Path, required=True)
    build_package(parser.parse_args())
