import argparse

import numpy as np
from scipy.linalg import hadamard
from scipy.optimize import linprog

from placement import DEVICES, load_device
from readout import save_result


SITES = (0, 2, 6, 8, 1, 3, 4, 5, 7)
EDGES = [(left, right) for left, first in enumerate(SITES)
         for right, second in enumerate(SITES) if left < right
         and abs(first//3-second//3)+abs(first%3-second%3) == 1]
LABELS = np.arange(512, dtype=np.int32)
SYNDROME = hadamard(32).astype(float)/32


def layers(edges):
    yield ()
    for index, (left, right) in enumerate(edges):
        later = [edge for edge in edges[index+1:] if left not in edge and right not in edge]
        for tail in layers(later):
            yield ((left, right),)+tail
            yield ((right, left),)+tail


def propagation(layer):
    labels = LABELS.copy()
    active = np.zeros_like(labels)
    for control, target in layer:
        active += (labels & ((1 << control) | (1 << target))) != 0
        labels ^= ((labels >> target) & 1) << control
    return labels, active


def schedules(mode):
    first_layers = [layer for layer in layers(EDGES) if all(control < 4 for control, target in layer)]
    all_layers = list(layers(EDGES))
    if mode == 'smoke':
        first_layers = first_layers[:3]
    choices = []
    for first in first_layers:
        occupied = set(range(4)) | {target for control, target in first}
        for second in all_layers:
            if all(control in occupied for control, target in second):
                choices.append((first, second, all(target not in occupied for control, target in second)))
    return choices


def spectra(choices):
    maps = {layer: propagation(layer) for first, second, repeat in choices for layer in (first, second)}
    weights = np.empty((len(choices), 512), dtype=np.uint8)
    counts = np.empty_like(weights)
    for index, (first, second, repeat) in enumerate(choices):
        perm, hits = maps[first]
        output, later = maps[second]
        weights[index] = np.bitwise_count(output[perm])
        counts[index] = hits+later[perm]
    return weights, counts


def information(weights, counts, flip, noise):
    amplitudes = (1-2*flip)**np.arange(10)
    retention = (1-noise)**np.arange(9)
    rows = []
    for start in range(0, len(weights), 1024):
        spectrum = amplitudes[weights[start:start+1024]]*retention[counts[start:start+1024]]
        signed = spectrum.reshape(-1, 32, 16).transpose(0, 2, 1) @ SYNDROME
        mass = signed[:, :1]
        assert np.min(mass) > 0 and np.max(abs(mass.sum(axis=2)-1)) < 1.e-12
        rows.append(((signed[:, 1:]**2)/mass).sum(axis=2))
    return np.concatenate(rows)


def check_channel(plan, flip, noise):
    kernel = np.eye(512, 16)
    for layer in plan[:2]:
        for control, target in layer:
            kernel = kernel[LABELS ^ (((LABELS >> control) & 1) << target)]
            replaced = .5*(kernel+kernel[LABELS ^ (1 << control)])
            replaced = .5*(replaced+replaced[LABELS ^ (1 << target)])
            kernel = (1-noise)*kernel+noise*replaced
    for site in range(9):
        kernel = (1-flip)*kernel+flip*kernel[LABELS ^ (1 << site)]
    signs = kernel @ hadamard(16)
    return ((signs[:, 1:]**2)/signs[:, :1]).sum(axis=0)/16


def name_plan(plan):
    return [[[SITES[control], SITES[target]] for control, target in layer] for layer in plan[:2]]


def low_noise(flip):
    def physical(*pairs):
        return tuple((SITES.index(source), SITES.index(target)) for source, target in pairs)

    first = physical((0, 1), (2, 5), (6, 3), (8, 7))
    cycle = (first, physical((0, 3), (2, 1), (6, 7), (8, 5)), False)
    repeat = (first, physical((1, 4)), True)
    for plan in (cycle, repeat):
        for layer in plan[:2]:
            assert all(tuple(sorted(pair)) in EDGES for pair in layer)
            assert len({site for pair in layer for site in pair}) == 2*len(layer)
    weights, counts = spectra([cycle, repeat])
    curve = []
    for probability in np.geomspace(flip/16, 4*flip, 61):
        response = information(weights, counts, probability, 0.)
        direct = np.stack([check_channel(plan, probability, 0.) for plan in [cycle, repeat]])
        assert abs(response-direct).max() < 1.e-10
        factors = 1/response.min(axis=1)-1
        majority_bound = (1-2*28*probability**2)**(-2)-1
        assert factors[0] <= majority_bound+1.e-12
        assert factors[1] >= .5*((1-2*probability)**(-2)-1)-1.e-12
        curve.append(dict(p=float(probability), cycle=float(factors[0]), repeat=float(factors[1])))
    print('sweep endpoints', curve[0], curve[-1], flush=True)
    return dict(cycle=name_plan(cycle), repeat=name_plan(repeat), curve=curve)


def optimize(info, choices, indices):
    matrix = info[indices]
    single = matrix.min(axis=1)
    best = int(np.argmax(single))
    unique, positions = np.unique(matrix.round(12), axis=0, return_index=True)
    game = matrix[positions]
    inequalities = np.column_stack([game, -np.ones(len(unique))])
    solution = linprog(np.r_[np.zeros(15), 1.], A_ub=inequalities, b_ub=np.zeros(len(unique)),
                       A_eq=np.r_[np.ones(15), 0.][None, :], b_eq=[1.], method='highs',
                       options={'dual_feasibility_tolerance': 1.e-10, 'primal_feasibility_tolerance': 1.e-10})
    if not solution.success:
        raise RuntimeError(solution.message)
    weights = np.maximum(-solution.ineqlin.marginals, 0.)
    weights /= weights.sum()
    adversary = np.maximum(solution.x[:-1], 0.)
    adversary /= adversary.sum()
    guarantee = float((weights @ game).min())
    bound = float((matrix @ adversary).max())
    assert -1.e-12 < bound-guarantee < 1.e-8 and guarantee >= single[best]-1.e-8
    policies = [dict(probability=float(weights[index]), layers=name_plan(choices[indices[positions[index]]]))
                for index in np.flatnonzero(weights)]
    return dict(fixed=2/float(single[best]), mixture=2/guarantee, dual=2/bound, gap=bound-guarantee,
                plan=name_plan(choices[indices[best]]), policies=policies, dual_parities=adversary.tolist())


def run(mode):
    metadata = [load_device(device)[2] for device in DEVICES]
    flip = float(np.median([entry['median_assignment'] for entry in metadata]))
    noise = float(4*np.median([entry['median_gate'] for entry in metadata])/3)
    choices = schedules(mode)
    repeat = np.flatnonzero([entry[2] for entry in choices])
    weights, counts = spectra(choices)
    result = dict(sites=SITES, schedules=len(choices), repeat=len(repeat), flip=flip, noise=noise,
                  assignment=[entry['median_assignment'] for entry in metadata],
                  infidelity=[entry['median_gate'] for entry in metadata], low_noise=low_noise(flip), rows=[])
    checks = np.arange(len(choices)) if mode == 'full' else np.arange(min(16, len(choices)))
    reference = information(weights, counts, flip, noise)
    residual = max(float(abs(check_channel(choices[index], flip, noise)-reference[index]).max()) for index in checks)
    assert residual < 1.e-11
    result.update(checks=len(checks), max_residual=residual)
    print('schedules', len(choices), 'repeat', len(repeat), 'residual', residual, flush=True)
    grid = np.unique(np.r_[np.linspace(0, 2*flip, 41), noise]) if mode == 'full' else [0., noise, 2*flip]
    for gamma in grid:
        info = information(weights, counts, flip, gamma)
        direct = 2/(1-2*flip)**8
        assert abs(2/info[0].min()-direct) < 1.e-10
        groups = {key: optimize(info, choices, indices) for key, indices in
                  [('repetition', repeat), ('general', np.arange(len(choices)))]}
        assert groups['general']['mixture'] <= groups['repetition']['mixture']+1.e-7
        row = dict(gamma=float(gamma), direct=direct, **groups)
        if gamma == noise and mode == 'full':
            example = result['low_noise']['cycle']
            cycle_index = next(index for index, plan in enumerate(choices) if name_plan(plan) == example)
            row['cycle_variance'] = 2/float(info[cycle_index].min())
            assert abs(row['cycle_variance']-row['general']['mixture']) < 1.e-8
        result['rows'].append(row)
        if gamma in (0., noise, 2*flip):
            print('p, gamma, direct', flip, gamma, direct, 'fixed, mixed',
                  [(entry['fixed'], entry['mixture']) for entry in groups.values()], flush=True)
    save_result('plaquette', mode, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
