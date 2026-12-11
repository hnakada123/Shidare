#!/usr/bin/env python3
"""PyTorch GPU trainer CLI for Shidare NNUE v3/v4 (SHIDNN01 v3/v4)."""
from shidare_tools.nnue.trainer import argument_parser, train as _train


def train(args):
    return _train(args, entry_file=__file__)


if __name__ == '__main__':
    train(argument_parser().parse_args())
