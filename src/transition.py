import argparse

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy

from pauli_check import exponent
from readout import binary_channel, capacity_bounds, exact_codes, save_result


def entropy(probability):
    return -(xlogy(probability, probability)+xlogy(1-probability, 1-probability))/np.log(2)


def divergence(probability, noise):
    return float(-entropy(probability)-probability*np.log2(noise)-(1-probability)*np.log2(1-noise))


def run(mode):
    noise = 1/8
    capacity = 1-entropy(noise)
    checks = []
    for outputs in range(2, 5):
        channel = binary_channel([(noise, noise)]*outputs)
        for bits in range(1, outputs+1):
            lower, upper = capacity_bounds(bits, outputs, noise)
            _, qualities = exact_codes(channel, 2**bits)
            assert lower-1e-12 <= qualities.mean() <= qualities.max() <= upper+1e-12
            checks.append(dict(bits=bits, outputs=outputs, random_mean=qualities.mean(),
                               optimum=qualities.max(), lower=lower, upper=upper))
    envelopes = []
    for outputs in ([32, 64] if mode == 'smoke' else [128, 2048]):
        for bits in range(int(.26*outputs), int(.68*outputs)+1, max(1, outputs//512)):
            lower, upper = capacity_bounds(bits, outputs, noise)
            envelopes.append(dict(outputs=outputs, bits=bits, lower=lower, upper=upper))
    exponents = []
    for rate in np.linspace(.38, 1., 32 if mode == 'smoke' else 311):
        optimum, order = exponent(rate, noise)
        radius = brentq(lambda fraction: entropy(fraction)+rate-1, 0., noise) if rate > capacity else noise
        guess = max(0., divergence(radius, noise))
        assert optimum+1.e-10 >= guess and optimum < rate
        exponents.append(dict(rate=rate, precision=optimum, guess=guess, order=order))
    assert abs(exponents[-1]['precision']+np.log2(noise**2+(1-noise)**2)) < 1.e-10
    assert abs(exponents[-1]['guess']+np.log2(1-noise)) < 1.e-10
    print('exact cases', len(checks), 'capacity', capacity, 'envelopes', len(envelopes), 'endpoint', exponents[-1])
    save_result('transition', mode, dict(noise=noise, capacity=capacity, checks=checks,
                                        envelopes=envelopes, exponents=exponents))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
