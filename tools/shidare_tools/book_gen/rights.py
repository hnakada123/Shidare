"""自己生成定跡の出典表示（NOTICE.txt）と再配布確認記録（redistribution.json）。"""
from __future__ import annotations

from datetime import date


def build_rights_documents(report, output_db):
    identity = ', '.join(report['engine_identity']) or 'Unknown engine'
    is_shidare_only = any(line.startswith('id name Shidare') for line in report['engine_identity'])
    eval_desc = report.get('eval_file') or 'Handcrafted evaluation (built-in HCE)'
    eval_sha = report.get('eval_sha256') or 'builtin-hce'
    today = date.today().isoformat()

    if is_shidare_only:
        notice = '\n'.join([
            'Shidare 自己生成定跡の出典と配布条件',
            '',
            '生成方式: 外部棋譜を使用せず、Shidare 自身の探索と Minimax 後退解析のみで生成（self-search）',
            f'生成エンジン: {identity}',
            f'エンジン SHA-256: {report["engine_sha256"]}',
            f'評価関数: {eval_desc}',
            f'評価関数 SHA-256: {eval_sha}',
            f'定跡ファイル: {output_db.name}',
            f'定跡 SHA-256: {report["book_sha256"]}',
            '',
            'この定跡は外部棋譜および第三者評価関数を使用しておらず、Shidare プロジェクト自身の成果物として',
            'リポジトリの LICENSE（GNU General Public License v3.0）の下で再配布されます。',
            '',
        ])
        redistribution = {
            'schema_version': 1,
            'source_type': 'self-search',
            'checked_on': today,
            'status': 'confirmed',
            'book_sha256': report['book_sha256'],
            'engine_sha256': report['engine_sha256'],
            'eval_sha256': report.get('eval_sha256'),
            'scope': 'Shidare self-generated opening book (zero external corpus, zero external eval)',
            'permission_evidence_url': 'LICENSE',
            'permission_text': ('Generated exclusively by Shidare using its own evaluation function '
                                'without external game records; distributed under Shidare GPL-3.0 LICENSE.'),
            'release_book_ready': True,
        }
    else:
        notice = '\n'.join([
            '定跡の出典と配布確認（要ライセンス確認）',
            '',
            '生成方式: 外部 USI エンジンによる探索生成（self-search）',
            f'生成エンジン: {identity}',
            f'エンジン SHA-256: {report["engine_sha256"]}',
            f'評価関数: {eval_desc}',
            f'評価関数 SHA-256: {eval_sha}',
            f'定跡 SHA-256: {report["book_sha256"]}',
            '',
            'Shidare 以外のエンジンで生成されているため、使用したエンジンおよび評価関数の',
            '再配布条件を確認し、redistribution.json を更新するまで正式配布できません。',
            '',
        ])
        redistribution = {
            'schema_version': 1,
            'source_type': 'self-search',
            'checked_on': today,
            'status': 'unconfirmed',
            'book_sha256': report['book_sha256'],
            'engine_sha256': report['engine_sha256'],
            'eval_sha256': report.get('eval_sha256'),
            'scope': f'Opening book generated with external engine ({identity})',
            'permission_evidence_url': None,
            'permission_text': None,
            'release_book_ready': False,
        }
    return notice, redistribution
