#!/usr/bin/env python3
"""Generate black-perspective NNUE targets from any configured USI engine.

Use --engine to choose an external teacher; the local engine also works for
pipeline checks. --positions accepts JSONL {sfen, source_game}; otherwise play
games with random opening moves and record teacher searches. An external
engine's model location can be supplied with repeated --option Name=Value.
"""
from shidare_tools.analysis import (
    capture_or_promotion,
    generate_teacher_data,
    sampling_offset,
    teacher_argument_parser,
)
from shidare_tools.engines import Referee, Teacher


def generate(**kwargs):
    """教師局面を生成して output（JSONL）と output.json（報告）を書く。既定値は CLI と同じ。"""
    return generate_teacher_data(entry_file=__file__, teacher_cls=Teacher, referee_cls=Referee, **kwargs)


def argument_parser():
    return teacher_argument_parser(__doc__)


if __name__ == '__main__':
    generate(**vars(argument_parser().parse_args()))
