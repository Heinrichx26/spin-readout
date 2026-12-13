import argparse
import itertools
from collections import deque

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import binom

from readout import binary_channel, capacity_bounds, collision, exact_codes, quantum_collision, sample_isometry, save_result


def operators(bits):
    local = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    elements = [np.eye(1)]
    for _ in range(bits):
        elements = [np.kron(left, right) for left in elements for right in local]
    return np.array(elements[1:])


def cliffords(bits):
    dimension = 2**bits
    single = [np.array([[1., 1.], [1., -1.]])/np.sqrt(2), np.diag([1., 1j])]
    generators = single
    if bits == 2:
        generators = [np.kron(left, np.eye(2)) for left in single]
        generators += [np.kron(np.eye(2), right) for right in single]
        generators.append(np.eye(4)[[0, 1, 3, 2]])
    queue = deque([np.eye(dimension, dtype=complex)])
    seen = set()
    while queue:
        unitary = queue.popleft()
        pivot = unitary.flat[np.flatnonzero(abs(unitary) > 1e-7)[0]]
        signature = np.rint((unitary/pivot).view(float)*10).astype(np.int16).tobytes()
        if signature not in seen:
            seen.add(signature)
            yield unitary
            queue.extend(generator @ unitary for generator in generators)


def verify_scores(bits, generator):
    dimension = 2**bits
    paulis = operators(bits)
    rotations = np.stack(list(cliffords(bits)))
    assert len(rotations) == {1: 24, 2: 11520}[bits]
    kernel = generator.dirichlet(np.ones(7), size=2*dimension).T
    codes, qualities = exact_codes(kernel, dimension)
    choices = {'coherent': sample_isometry(generator, 2*dimension, dimension),
               'code': np.eye(2*dimension)[:, codes[qualities.argmax()]],
               'ideal': np.eye(dimension)}
    summary = []
    for kind, matrix in choices.items():
        channel = np.eye(dimension) if kind == 'ideal' else kernel
        effects = np.einsum('xi,yx,xj->yij', matrix.conj(), channel, matrix, optimize=True)
        quality = quantum_collision(matrix, channel)
        cost = len(paulis)/(dimension*quality-1)
        mean = np.zeros_like(paulis)
        second = np.zeros_like(paulis)
        trace_errors = []
        for batch in np.array_split(rotations, max(len(rotations)//128, 1)):
            rotated = batch[:, None].conj().swapaxes(-1, -2) @ effects @ batch[:, None]
            mass = rotated.trace(axis1=-1, axis2=-2).real
            signal = np.einsum('byij,pji->byp', rotated, paulis, optimize=True).real
            scores = signal/mass[:, :, None]
            trace_errors.extend(abs((scores*signal).sum(axis=(1, 2))/dimension-(dimension*quality-1)))
            mean += np.einsum('byp,byij->pij', scores*cost, rotated, optimize=True)
            second += np.einsum('byp,byij->pij', (scores*cost)**2, rotated, optimize=True)
        residuals = [max(trace_errors), abs(mean/len(rotations)-paulis).max(),
                     abs(second/len(rotations)/cost-np.eye(dimension)).max()]
        assert max(residuals) < 2e-10
        summary.append(dict(bits=bits, kind=kind, bases=len(rotations), quality=quality,
                            cost=cost, trace_error=residuals[0], mean_error=residuals[1],
                            relative_second_error=residuals[2]))
    return summary


def exponent(rate, noise):
    def value(order):
        return order*(rate-1)-np.log2(noise**(1+order)+(1-noise)**(1+order))
    optimum = minimize_scalar(lambda order: -value(order), bounds=(0., 1.), method='bounded')
    return max((value(order), order) for order in [0., optimum.x, 1.])


def check_moment(generator, mode):
    records = []
    for outputs in range(2, 5 if mode == 'smoke' else 8):
        noise = generator.uniform(.002, .48, outputs)
        kernel = binary_channel(zip(noise, noise))
        gaps = []
        for _ in range(8 if mode == 'smoke' else 128):
            bits = generator.integers(1, outputs+1).item()
            samples = generator.choice(2**outputs, 2**bits, replace=True)
            quality = collision(kernel[:, samples])
            for order in np.linspace(0, 1, 11):
                bound = 2**(order*(outputs-bits))*np.prod(noise**(1+order)+(1-noise)**(1+order))
                gaps.append(float(bound-quality))
        assert min(gaps) >= -1e-11
        records.append(dict(outputs=outputs, cases=len(gaps), min_gap=min(gaps)))
    return records


def rate_scan(mode):
    noise = 1/8
    rows = []
    for outputs in ([16, 64] if mode == 'smoke' else [16, 64, 256, 1024, 4096, 16384]):
        weights = np.arange(outputs+1)
        log_pmf = binom.logpmf(weights, outputs, noise)
        log_weight = weights*np.log(noise)+(outputs-weights)*np.log1p(-noise)
        for bits in range(outputs//4, outputs+1, outputs//16):
            rate = bits/outputs
            bound, order = exponent(rate, noise)
            log_comp = (bits-outputs)*np.log(2)+np.log1p(-np.exp2(-float(bits)))-np.log1p(-np.exp2(-float(outputs)))
            achieved = -logsumexp(log_pmf-np.logaddexp(0., log_comp-log_weight))/(outputs*np.log(2))
            assert bound <= achieved+1e-10
            if outputs <= 256:
                lower, upper = capacity_bounds(bits, outputs, noise)
                assert abs(2**(-achieved*outputs)-lower) < 1.e-10
            else:
                upper = None
            rows.append(dict(outputs=outputs, rate=rate, order=order, converse=bound,
                             random_code=achieved, map_upper=upper))
    return rows


def run(mode):
    generator = np.random.default_rng(219532)
    scores = list(itertools.chain.from_iterable(verify_scores(bits, generator)
                  for bits in ([1] if mode == 'smoke' else [1, 2])))
    moments = check_moment(generator, mode)
    rates = rate_scan(mode)
    print('scores', scores[-3:])
    print('bound checks', sum(row['cases'] for row in moments), 'min gap', min(row['min_gap'] for row in moments))
    print('rate scan', rates[-5], rates[-1])
    save_result('pauli', mode, dict(seed=219532, scores=scores, moments=moments, noise=1/8, rates=rates))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
