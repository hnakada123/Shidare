"""対局結果の集計: 勝ち点と、色を入れ替えた対の平均のブートストラップ信頼区間。"""
import random
import statistics


def book_score(outcome, side, book_side):
    if outcome == 'draw':
        return 0.5
    winner = side if outcome == 'win' else ('w' if side == 'b' else 'b')
    return float(winner == book_side)


def percentile(values, proportion):
    ordered = sorted(values)
    index = (len(ordered) - 1) * proportion
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def paired_interval(pair_means, seed=20260930, samples=10000):
    rng = random.Random(seed)
    estimates = [statistics.fmean(rng.choices(pair_means, k=len(pair_means))) for _ in range(samples)]
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]
