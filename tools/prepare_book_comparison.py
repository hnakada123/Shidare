#!/usr/bin/env python3
"""過去の開始局面・元棋譜を除外して、新しい先後交換用局面を固定する。"""
import argparse
from pathlib import Path

from shidare_tools.cli import positive
from shidare_tools.files import digest_file, frozen_manifest
from shidare_tools.openings import collect_exclusions, sample_holdout_openings


def prepare(args):
    root = Path(__file__).resolve().parents[1]
    exclusions = {str(path.resolve().relative_to(root)): digest_file(path) for path in args.exclude_openings}
    excluded_positions, excluded_games = collect_exclusions(args.exclude_openings)
    openings, corpus, _, selected = sample_holdout_openings(
        args.work_db,
        args.pairs,
        args.seed,
        prefix_lengths=(4, 6, 8),
        excluded_positions=excluded_positions,
        excluded_games=excluded_games,
        unique_source_games=True,
    )
    suite = {'schema_version': 1, 'seed': args.seed, 'pairs': args.pairs,
             'source_corpus_sha256': corpus, 'exclusions': exclusions,
             'sampling': 'round-robin prefixes 4/6/8; unique SFEN and source game; no book-hit/score/match-outcome selection',
             'selected_by_prefix_length': selected,
             'limitation': 'Game-level holdout; common opening positions may also occur in training games',
             'openings': openings}
    frozen_manifest(args.output, suite)
    print(f'Frozen {args.pairs} holdout positions plus startpos: {args.output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-db', type=Path, required=True)
    parser.add_argument('--exclude-openings', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=positive, default=40)
    parser.add_argument('--seed', type=int, default=20261002)
    prepare(parser.parse_args())
