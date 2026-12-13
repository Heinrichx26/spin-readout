import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import binom, norm

ROOT = Path(__file__).resolve().parents[1]


def save_result(name, mode, result):
    target = ROOT / 'results' / f'{name}_{mode}.json'
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')


def binary_channel(pairs):
    kernel = np.ones((1, 1))
    for false_one, false_zero in pairs:
        kernel = np.kron([[1-false_one, false_zero], [false_one, 1-false_zero]], kernel)
    return kernel


def collision(kernel):
    masses = kernel.sum(axis=1)
    return float(np.divide((kernel**2).sum(axis=1), masses, where=masses > 0,
                           out=np.zeros_like(masses)).sum()/kernel.shape[1])


def quantum_collision(isometry, kernel):
    effects = np.einsum('xi,yx,xj->yij', isometry.conj(), kernel, isometry, optimize=True)
    masses = np.trace(effects, axis1=1, axis2=2).real
    purity = (abs(effects)**2).sum(axis=(1, 2))
    return float(np.divide(purity, masses, where=masses > 0,
                           out=np.zeros_like(masses)).sum()/isometry.shape[1])


def exact_codes(kernel, dimension):
    supports = np.array(list(itertools.combinations(range(kernel.shape[1]), dimension)))
    quality = np.array([collision(kernel[:, code]) for code in supports])
    return supports, quality


def sample_isometry(generator, rows, columns):
    shape = (rows, columns)
    return np.linalg.qr(generator.normal(size=shape)+1j*generator.normal(size=shape))[0]


def compare_measurements(generator, bits, outputs, trials):
    dimension = 2**bits
    width = 2**outputs
    kernels = {'symmetric':binary_channel([(1/8, 1/8)]*outputs),
               'asymmetric':binary_channel(generator.uniform(0, .5, size=(outputs, 2)))}
    random_kernel = generator.dirichlet(np.ones(width), size=width).T
    kernels['correlated'] = random_kernel
    kernels['zero_entries'] = (random_kernel > 1/width)*random_kernel
    kernels['zero_entries'] /= kernels['zero_entries'].sum(axis=0)
    summary = []
    for name, kernel in kernels.items():
        codes, quality = exact_codes(kernel, dimension)
        best = codes[quality.argmax()]
        equality = quantum_collision(np.eye(width)[:, best], kernel)
        assert abs(equality-quality.max()) < 2.e-12
        gaps, quantum = [], []
        for _ in range(trials):
            frame = sample_isometry(generator, width, dimension)
            weights = abs(np.linalg.det(frame[codes]))**2
            assert abs(weights.sum()-1) < 1.e-11
            value = quantum_collision(frame, kernel)
            gaps.append(float(weights@quality-value))
            quantum.append(value)
        assert min(gaps) > -2.e-11
        summary.append(dict(inputs=bits, outputs=outputs, channel=name, supports=len(codes),
                            trials=trials, best_support=best.tolist(), maximum=float(quality.max()),
                            largest_quantum=max(quantum), min_determinantal_gap=min(gaps),
                            attained_residual=abs(equality-quality.max())))
    return summary


def capacity_bounds(bits, outputs, noise):
    weights = np.arange(outputs+1)
    probabilities = binom.pmf(weights, outputs, noise)
    log_kernel = weights*np.log(noise)+(outputs-weights)*np.log1p(-noise)
    log_competitor = (bits-outputs)*np.log(2)+np.log1p(-np.exp2(-float(bits)))-np.log1p(-np.exp2(-float(outputs)))
    lower = float(probabilities @ expit(log_kernel-log_competitor))
    room = 1 << (outputs-bits)
    upper = 0.
    layer = 1
    for weight in range(outputs+1):
        taken = min(room,layer)
        upper += float(probabilities[weight])*(taken/layer)
        room -= taken
        if room == 0:
            break
        layer = layer*(outputs-weight)//(weight+1)
    assert lower <= upper+2.e-10 and upper <= 1+2.e-10
    return lower, upper


def normal_window(noise, sizes):
    capacity = 1+noise*np.log2(noise)+(1-noise)*np.log2(1-noise)
    spread = np.sqrt(noise*(1-noise))*np.log2((1-noise)/noise)
    rows = []
    for outputs in sizes:
        for offset in [-1., 0., 1.]:
            bits = int(round(capacity*outputs-offset*spread*np.sqrt(outputs)))
            lower, upper = capacity_bounds(bits, outputs, noise)
            rows.append(dict(bits=bits, outputs=outputs, offset=offset, lower=lower, upper=upper,
                             gaussian=float(norm.cdf(offset))))
    return rows


def run(mode):
    generator = np.random.default_rng(413257)
    cases = [(1,2), (2,3)] if mode=='smoke' else [(1,2), (1,3), (2,3), (2,4), (3,4)]
    checks = []
    for bits, outputs in cases:
        checks.extend(compare_measurements(generator, bits, outputs, 6 if mode=='smoke' else 64))
    window = normal_window(1/8, [64,256] if mode=='smoke' else [64,256,1024,4096,16384])
    print('comparisons', sum(row['trials'] for row in checks), 'min slack', min(row['min_determinantal_gap'] for row in checks))
    print('binomial bounds',window[-3:])
    save_result('readout',mode,dict(seed=413257,checks=checks,noise=1/8,window=window))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    run(parser.parse_args().mode)
