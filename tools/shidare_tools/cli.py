"""argparse 用の値の検査。"""
import argparse


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number
