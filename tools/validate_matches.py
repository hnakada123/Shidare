#!/usr/bin/env python3
"""Replay saved book/engine matches and verify pairing, adjudication and scores."""
import argparse
from pathlib import Path

from shidare_tools.cli import positive
from shidare_tools.match_validate import validate_match_run, verify_match_game


def verify(args, game, opening, manifest):
    return verify_match_game(args.referee, game, opening, manifest)


def run(args):
    return validate_match_run(args.output, args.referee, args.workers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--workers', type=positive, default=4)
    run(parser.parse_args())
