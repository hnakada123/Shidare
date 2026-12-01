#!/usr/bin/env python3
"""Prepare sharded teacher JSONL for memory-mapped NNUE training."""
import argparse
import json
from pathlib import Path

from nnue_data import prepare


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation-fraction', type=float, default=.2)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--score-clip', type=float, default=3000, help='Absolute CP clipping threshold, 300..20000')
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.output, args.seed, args.validation_fraction, args.score_clip), indent=2))
