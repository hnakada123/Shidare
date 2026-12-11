#!/usr/bin/env python3
"""Build a self-generated DB2016 opening book by engine search and Minimax backpropagation.

No external game records (corpus) are required. Separate asymmetric narrow repertoire trees
for Black and White are grown from the initial position (plus optional weak-position
injections from match logs), backed up with cycle-safe Minimax retrograde analysis, and
merged into a single DB2016 book with reproducible provenance and audit reports.

Python standard library only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from shidare_tools.book_gen import (
    DEFAULT_FIRST_MOVES,
    DEFAULT_OPP_FIRST_MOVES,
    SCHEMA_VERSION,
    build_rights_documents,
    compute_minimax,
    deepen_work_db as cmd_deepen,
    expand_work_db as cmd_expand,
    export_book_from_store,
    extract_move_sequences,
    find_holes,
    init_work_db as cmd_init,
    inject_work_db as cmd_inject,
    pv_line,
    select_frontier,
    status_work_db as cmd_status,
)
from shidare_tools.cli import non_negative, positive

DEFAULT_ENGINE = Path('build/shidare')
DEFAULT_REFEREE = Path('build/shidare_match_referee')


def cmd_export(args):
    return export_book_from_store(args, entry_file=__file__)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_init = sub.add_parser('init', help='initialize a self-search opening book work DB')
    p_init.add_argument('--work-db', type=Path, required=True)
    p_init.add_argument('--engine', type=Path, default=DEFAULT_ENGINE)
    p_init.add_argument('--eval-file', type=Path, help='NNUE model path (passed as EvalFile)')
    p_init.add_argument('--referee', type=Path, default=DEFAULT_REFEREE)
    p_init.add_argument('--sides', choices=('both', 'black', 'white'), default='both')
    p_init.add_argument('--max-ply', type=positive, default=44)
    p_init.add_argument('--first-moves', nargs='+', default=DEFAULT_FIRST_MOVES,
                        help='allowed Black first moves (default: 2g2f)')
    p_init.add_argument('--opp-first-moves', nargs='+', default=DEFAULT_OPP_FIRST_MOVES,
                        help='opponent first moves always covered in White repertoire')
    p_init.add_argument('--option', action='append', default=[], help='extra USI Name=Value')

    p_exp = sub.add_parser('expand', help='grow repertoire trees and back up Minimax values')
    p_exp.add_argument('--work-db', type=Path, required=True)
    p_exp.add_argument('--engine', type=Path, help='override engine path (must match SHA-256 by default)')
    p_exp.add_argument('--eval-file', type=Path, help='override EvalFile path')
    p_exp.add_argument('--referee', type=Path, default=DEFAULT_REFEREE)
    p_exp.add_argument('--sides', choices=('both', 'black', 'white'))
    p_exp.add_argument('--budget-searches', type=positive, default=200,
                       help='number of node searches to perform in this run')
    p_exp.add_argument('--max-positions', type=non_negative, default=0,
                       help='stop once DB node count reaches this limit (0 = unlimited)')
    p_exp.add_argument('--our-nodes', type=positive, default=2000000,
                       help='search node budget on our turn')
    p_exp.add_argument('--opp-nodes', type=positive, default=1000000,
                       help='search node budget on opponent turn')
    p_exp.add_argument('--depth', type=positive, help='optional maximum depth cap per search')
    p_exp.add_argument('--our-multipv', type=positive, default=3)
    p_exp.add_argument('--opp-multipv', type=positive, default=5)
    p_exp.add_argument('--our-branching', type=positive, default=1)
    p_exp.add_argument('--opp-branching', type=positive, default=5)
    p_exp.add_argument('--opp-margin', type=non_negative, default=150,
                       help='expand opponent replies within this cp of opponent best')
    p_exp.add_argument('--early-ply', type=non_negative, default=10)
    p_exp.add_argument('--early-opp-margin', type=non_negative, default=250)
    p_exp.add_argument('--prune-advantage', type=positive, default=250,
                       help='stop expanding opponent branch when our advantage reaches this cp')
    p_exp.add_argument('--ply-penalty', type=non_negative, default=15)
    p_exp.add_argument('--workers', type=positive, default=4)
    p_exp.add_argument('--threads', type=positive, default=1, help='Threads per worker engine')
    p_exp.add_argument('--hash', type=positive, default=64, help='Hash MB per worker engine')
    p_exp.add_argument('--batch-size', type=positive, help='frontier nodes per DB commit & Minimax pass')
    p_exp.add_argument('--timeout', type=positive, default=600)
    p_exp.add_argument('--clear-hash', action='store_true')
    p_exp.add_argument('--allow-engine-change', action='store_true')
    p_exp.add_argument('--option', action='append', default=[])

    p_deep = sub.add_parser('deepen', help='re-search Minimax holes and PV leaves more deeply')
    p_deep.add_argument('--work-db', type=Path, required=True)
    p_deep.add_argument('--engine', type=Path)
    p_deep.add_argument('--eval-file', type=Path)
    p_deep.add_argument('--referee', type=Path, default=DEFAULT_REFEREE)
    p_deep.add_argument('--sides', choices=('both', 'black', 'white'))
    p_deep.add_argument('--nodes', type=positive, default=10000000)
    p_deep.add_argument('--depth', type=positive)
    p_deep.add_argument('--multipv', type=positive, default=4)
    p_deep.add_argument('--max-targets', type=positive, default=20)
    p_deep.add_argument('--black-floor', type=int, default=0,
                        help='treat Black-tree OUR nodes below this Minimax cp as holes')
    p_deep.add_argument('--white-floor', type=int, default=-120,
                        help='treat White-tree OUR nodes below this Minimax cp as holes')
    p_deep.add_argument('--workers', type=positive, default=2)
    p_deep.add_argument('--threads', type=positive, default=2)
    p_deep.add_argument('--hash', type=positive, default=256)
    p_deep.add_argument('--timeout', type=positive, default=1200)
    p_deep.add_argument('--clear-hash', action='store_true')
    p_deep.add_argument('--allow-engine-change', action='store_true')
    p_deep.add_argument('--option', action='append', default=[])

    p_inj = sub.add_parser('inject', help='inject move sequences from match tests as pinned positions')
    p_inj.add_argument('--work-db', type=Path, required=True)
    p_inj.add_argument('--input', type=Path, nargs='+', required=True,
                       help='match JSON or USI move-sequence text files')
    p_inj.add_argument('--referee', type=Path, default=DEFAULT_REFEREE)
    p_inj.add_argument('--sides', choices=('both', 'black', 'white'))
    p_inj.add_argument('--max-ply', type=positive)

    p_stat = sub.add_parser('status', help='show work DB statistics, PV, and top Minimax holes')
    p_stat.add_argument('--work-db', type=Path, required=True)
    p_stat.add_argument('--black-floor', type=int, default=0)
    p_stat.add_argument('--white-floor', type=int, default=-120)

    p_out = sub.add_parser('export', help='export DB2016 book, report, provenance, and optional rights')
    p_out.add_argument('--work-db', type=Path, required=True)
    p_out.add_argument('--output', type=Path, default=Path('book/shidare_book.db'))
    p_out.add_argument('--referee', type=Path, default=DEFAULT_REFEREE)
    p_out.add_argument('--sides', choices=('both', 'black', 'white'))
    p_out.add_argument('--max-candidates', type=positive, default=1,
                       help='max moves per position (1 = strict Minimax narrow book)')
    p_out.add_argument('--export-margin', type=non_negative, default=30,
                       help='when max-candidates > 1, keep moves within this cp of best')
    p_out.add_argument('--min-depth', type=positive, default=1)
    p_out.add_argument('--write-rights', action='store_true',
                       help='write adjacent NOTICE.txt and redistribution.json')
    p_out.add_argument('--notice', type=Path)
    p_out.add_argument('--redistribution', type=Path)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        'init': cmd_init,
        'expand': cmd_expand,
        'deepen': cmd_deepen,
        'inject': cmd_inject,
        'status': cmd_status,
        'export': cmd_export,
    }
    dispatch[args.command](args)


if __name__ == '__main__':
    main()
