"""対局結果の集計: 勝ち点、色を入れ替えた対の平均のブートストラップ信頼区間、五項 SPRT。"""
import math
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


def pentanomial(pair_means):
    """色を入れ替えた対の平均（0, .25, .5, .75, 1）の度数。"""
    return [sum(value == i / 4 for value in pair_means) for i in range(5)]


def constrained_distribution(counts, expectation):
    """Multinomial MLE with a fixed mean, solved with a one-dimensional dual.

    Lagrange multipliers give p_i = f_i / (1 + t * (x_i - mean)).
    The dual derivative is strictly decreasing, so bisection is sufficient.
    Zero cells receive 0.001 regularization to keep the five-point support.
    Mathematical reference: https://www.cantate.be/Fishtest/support_MLE_multinomial.pdf
    This implementation needs only the Python standard library.
    """
    weights = [max(float(c), 0.001) for c in counts]
    total = sum(weights)
    frequencies = [w / total for w in weights]
    offsets = [i / 4 - expectation for i in range(5)]
    lower = math.nextafter(-1 / max(offsets), math.inf)
    upper = math.nextafter(-1 / min(offsets), -math.inf)
    for _ in range(100):
        midpoint = (lower + upper) / 2
        derivative = sum(f * x / (1 + midpoint * x) for f, x in zip(frequencies, offsets))
        if derivative > 0:
            lower = midpoint
        else:
            upper = midpoint
    multiplier = (lower + upper) / 2
    return [f / (1 + multiplier * x) for f, x in zip(frequencies, offsets)]


def pentanomial_llr(counts, elo0, elo1):
    if len(counts) != 5 or any(c < 0 for c in counts) or not elo0 < elo1:
        raise ValueError('SPRT requires five nonnegative counts and elo0 < elo1')
    if not sum(counts):
        return 0.0
    means = [1 / (1 + 10 ** (-elo / 400)) for elo in (elo0, elo1)]
    distributions = [constrained_distribution(counts, mean) for mean in means]
    return sum(max(float(count), 0.001) * math.log(p1 / p0)
               for count, p0, p1 in zip(counts, *distributions))


def sprt(pair_means, elo0, elo1, alpha, beta, min_pairs):
    """対の平均に対する五項 SPRT。status は running / accepted_h1 / accepted_h0。"""
    counts = pentanomial(pair_means)
    llr = pentanomial_llr(counts, elo0, elo1)
    lower = math.log(beta / (1 - alpha))
    upper = math.log((1 - beta) / alpha)
    status = 'running'
    if len(pair_means) >= min_pairs:
        if llr >= upper:
            status = 'accepted_h1'
        elif llr <= lower:
            status = 'accepted_h0'
    return {'model': 'pentanomial_generalized_logistic', 'elo0': elo0, 'elo1': elo1, 'alpha': alpha,
            'beta': beta, 'llr': llr, 'lower_bound': lower, 'upper_bound': upper,
            'pairs': len(pair_means), 'pentanomial': counts, 'status': status}
