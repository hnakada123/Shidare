#!/usr/bin/env python3
"""３条件比較を再生し、時計・定跡照合・先後交換・終局・集計を独立に確認する。"""
import argparse
from pathlib import Path

from shidare_tools.cli import positive
from shidare_tools.match_validate import (
    compute_novelty_report,
    read_book_moves as read_book,
    validate_book_comparison_run,
    verify_book_comparison_game,
    verify_holdout_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def verify_holdout(suite, work_db):
    return verify_holdout_suite(suite, work_db, REPO_ROOT)


def novelty_report(args, suite, games):
    return compute_novelty_report(args.referee, args.prior_analysis, suite, games)


def verify(args, game, job, manifest, books):
    return verify_book_comparison_game(args.referee, game, job, manifest, books)


def run(args):
    return validate_book_comparison_run(args, repo_root=REPO_ROOT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--current', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--workers', type=positive, default=4)
    parser.add_argument('--work-db', type=Path, help='任意: 元棋譜のholdout属性と過去集合からの分離も確認する')
    parser.add_argument('--prior-analysis', type=Path, nargs='+', help='任意: 保存済み解析の根局面との重複を確認し補足集計する')
    parser.add_argument('--archive-games', action='store_true', help='検証に通った棋譜を再現可能なZIPにも保存する')
    run(parser.parse_args())
