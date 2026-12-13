import argparse
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np
from scipy.optimize import linprog

from readout import save_result


@lru_cache(None)
def layer(symbols):
    if len(symbols) <= 1:
        return frozenset([symbols])
    first, rest = symbols[0], symbols[1:]
    images = {tuple(sorted((first, *tail))) for tail in layer(rest)}
    for index, second in enumerate(rest):
        if index and second == rest[index-1]:
            continue
        tails = layer(rest[:index]+rest[index+1:])
        for control in {first, second}:
            if control:
                images.update(tuple(sorted((control, first ^ second, *tail))) for tail in tails)
    return frozenset(images)


def check_maps(width):
    masks = (0,)*(width-4)+(1, 2, 4, 8)
    def generate(free):
        if not free:
            yield ()
            return
        site = max(free)
        for tail in generate(free-{site}):
            yield tail
        for partner in sorted(free-{site}):
            for tail in generate(free-{site, partner}):
                yield ((site, partner), *tail)
                yield ((partner, site), *tail)

    patterns = list(generate(set(range(width))))
    def expand(previous):
        outputs = set()
        for source in previous:
            for gates in patterns:
                target = list(source)
                for origin, destination in gates:
                    target[destination] ^= source[origin]
                outputs.add(tuple(sorted(target)))
        return outputs
    return expand(expand([masks]))


def encoded(symbols):
    return tuple(sum(((symbol & word).bit_count() % 2) << index for index, symbol in enumerate(symbols))
                 for word in range(16))


def coefficient(words, width):
    inverse = {value: label for label, value in enumerate(words)}
    assert len(inverse) == 16
    classes = defaultdict(list)
    for position in range(width):
        mask = 1 << position
        leader = min(value ^ mask for value in words)
        classes[leader].append(inverse[mask ^ leader])
    costs = [Fraction(0) for weight in range(4)]
    for query in range(1, 16):
        for leader, labels in classes.items():
            minus = sum((label & query).bit_count() % 2 for label in labels)
            value = 4*minus if leader == 0 else Fraction(4*minus*(len(labels)-minus), len(labels))
            costs[query.bit_count()-1] += value
    return tuple(cost/comb(4, weight) for weight, cost in enumerate(costs, 1))


def certify(rows):
    matrix = np.array(rows, dtype=float)
    fit = linprog([0., 0., 0., 0., -1.], A_ub=np.column_stack((-matrix, np.ones(len(rows)))),
                  b_ub=np.zeros(len(rows)), A_eq=[[1., 1., 1., 1., 0.]], b_eq=[1.], method='highs')
    assert fit.success
    prior = [Fraction(float(value)).limit_denominator(100000) for value in fit.x[:4]]
    law = [Fraction(-float(value)).limit_denominator(100000) for value in fit.ineqlin.marginals]
    assert sum(prior) == sum(law) == 1 and min(prior+law) >= 0
    lower = min(sum(cost*mass for cost, mass in zip(row, prior)) for row in rows)
    upper = max(sum(cost*mass for cost, mass in zip(column, law)) for column in zip(*rows))
    assert lower == upper
    return lower, prior, [(index, mass) for index, mass in enumerate(law) if mass]


def slope_check(words, width, predictions):
    distances = np.bitwise_count(np.arange(2**width)[:, None] ^ np.array(words)[None, :]).astype(int)
    signs = np.array([[(-1)**((word & query).bit_count()) for query in range(1, 16)] for word in range(16)])
    estimates = []
    for probability in (2.**-17, 2.**-18):
        channel = probability**distances*(1-probability)**(width-distances)
        info = ((channel @ signs)**2/channel.sum(axis=1, keepdims=True)).sum(axis=0)/16
        estimates.append((1-info)/probability)
    slopes = 2*estimates[1]-estimates[0]
    return max(abs(float(expected)-float(np.mean([slopes[query-1] for query in range(1, 16)
                                                  if query.bit_count() == weight])))
               for weight, expected in enumerate(predictions, 1))


def enumerate_width(width):
    initial = (0,)*(width-4)+(1, 2, 4, 8)
    codes = sorted({output for middle in layer(initial) for output in layer(middle)})
    assert set(codes) == check_maps(width)
    distance = 0
    profiles = {}
    for symbols in codes:
        words = encoded(symbols)
        distance = max(distance, min(value.bit_count() for value in words[1:]))
        profiles.setdefault(coefficient(words, width), symbols)
    rows = sorted(profiles)
    optimum, prior, support = certify(rows)
    residual = max(slope_check(encoded(profiles[row]), width, row) for row in rows)
    assert residual < 1.e-6 and (distance >= 3) == (optimum == 0)
    print('sites', width, 'maps', len(codes), 'profiles', len(rows), 'distance', distance,
          'minimax', str(optimum), 'check', residual, flush=True)
    return dict(width=width, maps=len(codes), profiles=len(rows), distance=distance, coefficient=str(optimum),
                dual=list(map(str, prior)), mixture=[dict(symbols=profiles[rows[index]], probability=str(mass))
                                                    for index, mass in support], residual=residual)


def run(mode):
    example = (1, 2, 4, 8, 11, 13, 14)
    physical = [1, 2, 4, 8, 0, 0, 0]
    layers = [[(3, 4), (0, 5), (1, 6)], [(1, 4), (3, 5), (2, 6)], [(0, 4), (2, 5), (3, 6)]]
    for gates in layers:
        assert len(set(site for pair in gates for site in pair)) == 2*len(gates)
        for control, target in gates:
            physical[target] ^= physical[control]
    assert tuple(physical) == example
    assert min(value.bit_count() for value in encoded(example)[1:]) == 3
    assert not any(coefficient(encoded(example), 7))
    widths = [4, 6] if mode == 'smoke' else range(4, 9)
    save_result('budget', mode, dict(rows=[enumerate_width(width) for width in widths], three_layers=example,
                                     gates=layers))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
