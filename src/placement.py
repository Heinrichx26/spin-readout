import argparse
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from readout import ROOT, binary_channel, collision, save_result


DEVICES = ('brisbane', 'kyiv', 'sherbrooke', 'torino', 'fez', 'marrakesh')


def load_device(device):
    package = importlib.util.find_spec('qiskit_ibm_runtime')
    filename = f'props_{device}.json'
    path = ROOT/'data'/'calibration'/filename
    if not path.exists():
        original = Path(package.origin).parent/'fake_provider'/'backends'/device/filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(original.read_bytes())
    snapshot = json.loads(path.read_bytes())
    pairs = []
    for qubit in snapshot['qubits']:
        fields = {entry['name']: entry['value'] for entry in qubit}
        pairs.append((fields['prob_meas1_prep0'], fields['prob_meas0_prep1']))
    assert np.min(pairs) >= 0. and np.max(pairs) <= 1.
    edges = {}
    rejected = []
    for gate in snapshot['gates']:
        if len(gate['qubits']) != 2 or gate['gate'] not in {'cz', 'ecr', 'cx'}:
            continue
        error = next(field['value'] for field in gate['parameters'] if field['name'] == 'gate_error')
        edge = tuple(sorted(gate['qubits']))
        if not 0 <= error <= .75:
            rejected.append(gate['name'])
            continue
        if edge not in edges or error < edges[edge][0]:
            edges[edge] = (error, gate['name'])
    info = dict(device=device, date=snapshot['last_update_date'], sites=len(pairs), edges=len(edges),
                rejected=rejected, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                median_assignment=np.median(np.mean(pairs, axis=1)),
                median_gate=np.median([record[0] for record in edges.values()]))
    return pairs, edges, info


def scenarios(sites, active, gates, pairs, edges):
    size = 2**len(sites)
    labels = np.arange(size)
    kernels = np.eye(size)[None, :, :2**active]
    readout = binary_channel([pairs[site] for site in sites])
    for control, target in gates:
        edge = tuple(sorted((sites[control], sites[target])))
        error = edges[edge][0]
        index = labels ^ (((labels >> control) & 1) << target)
        ideal = kernels[:, index, :]
        mask_values = [0, 1 << control, 1 << target, (1 << control) | (1 << target)]
        kernels = np.concatenate([(1-1.25*error)*ideal+1.25*error*ideal[:, labels ^ mask, :]
                                  for mask in mask_values])
    return readout @ kernels


def parity_metrics(vertices, weights, nominal, posterior):
    size = nominal.shape[1]
    characters = np.array([[(-1)**((mask & word).bit_count()) for word in range(size)]
                           for mask in range(1, size)])
    estimate = posterior @ characters.T
    linear = (2*estimate[:, :, None]*characters[None, :, :]-estimate[:, :, None]**2)/size
    supports = np.einsum('vyx,ypx->vp', vertices, linear)
    values = weights @ supports
    ideal = vertices[0]
    masses = ideal.sum(axis=1, keepdims=True)
    signal = ideal @ characters.T
    perfect = np.divide(signal**2, masses, out=np.zeros_like(signal), where=masses > 0).sum(axis=0)/size
    assert abs(values.sum()+1-size*collision(nominal)) < 2e-12
    return float(values.min()), max(0., float(supports.min())), float(perfect.min())


def evaluate(sites, active, gates, pairs, edges, task):
    vertices = scenarios(sites, active, gates, pairs, edges)
    assert np.max(abs(vertices.sum(axis=1)-1)) < 2e-12
    weights = np.ones(1)
    for _ in gates:
        weights = np.kron([3/15, 4/15, 4/15, 4/15], weights)
    nominal = np.einsum('v,vyx->yx', weights, vertices)
    masses = nominal.sum(axis=1, keepdims=True)
    posterior = np.divide(nominal, masses, out=np.zeros_like(nominal), where=masses > 0)
    score = 2*posterior-(posterior**2).sum(axis=1, keepdims=True)
    lower = np.einsum('vyx,yx->v', vertices, score)/(2**active)
    quality = collision(nominal)
    assert abs(weights @ lower-quality) < 2e-12
    guaranteed = max(2.**(-active), min(float(lower.min()), quality))
    ideal = collision(vertices[0])
    if task == 'parity':
        quality, guaranteed, ideal = parity_metrics(vertices, weights, nominal, posterior)
    return dict(sites=sites, active=active, gates=gates, quality=quality,
                guaranteed=guaranteed, ideal=ideal)


def options(pairs, edges, task):
    neighbors = {site: set() for site in range(len(pairs))}
    for first, second in edges:
        neighbors[first].add(second)
        neighbors[second].add(first)
    for center, adjacent in neighbors.items():
        yield evaluate((center,), 1, (), pairs, edges, task)
        for leaf in sorted(adjacent):
            yield evaluate((center, leaf), 1, ((0, 1),), pairs, edges, task)
        for left, right in itertools.permutations(sorted(adjacent), 2):
            yield evaluate((center, left, right), 1, ((0, 1), (0, 2)), pairs, edges, task)
            yield evaluate((left, center, right), 1, ((0, 1), (1, 2)), pairs, edges, task)
            yield evaluate((left, right, center), 2, ((0, 2), (1, 2)), pairs, edges, task)


def choose(candidates, width, bits, key):
    best = {}
    for group in candidates:
        if group[key] <= 0:
            continue
        index = (tuple(sorted(group['sites'])), group['active'])
        if index not in best or group[key] > best[index][key]:
            best[index] = group
    groups = list(best.values())
    incidence = np.zeros((width+1, len(groups)))
    for column, group in enumerate(groups):
        incidence[list(group['sites']), column] = 1
        incidence[-1, column] = group['active']
    bound = LinearConstraint(csc_matrix(incidence), np.r_[np.zeros(width), bits], np.r_[np.ones(width), bits])
    costs = -np.log([group[key] for group in groups])
    solution = milp(costs, integrality=1, bounds=Bounds(0, 1), constraints=bound,
                    options={'mip_rel_gap': 1e-9, 'time_limit': 50.})
    if not solution.success:
        raise RuntimeError(solution.message)
    selected = [groups[index] for index in np.flatnonzero(solution.x > .5)]
    used = list(itertools.chain.from_iterable(group['sites'] for group in selected))
    assert len(used) == len(set(used)) and sum(group['active'] for group in selected) == bits
    quality = np.prod([group[key] for group in selected])
    assert abs(solution.fun+np.log(quality)) < 1.e-8
    return dict(quality=quality, upper=np.exp(-solution.mip_dual_bound), gap=solution.mip_gap,
                occupied=len(used), blocks=Counter(f"{group['active']}:{len(group['sites'])}" for group in selected),
                nominal=np.prod([group['quality'] for group in selected]),
                guaranteed=np.prod([group['guaranteed'] for group in selected]), placement=selected)


def cross_check(pairs, edges, task):
    small = pairs[:7]
    links = {edge: data for edge, data in edges.items() if max(edge) < len(small)}
    candidates = list(options(small, links, task))
    checks = []
    for key in ('quality', 'guaranteed'):
        best = 0.
        count = 0
        for length in (2, 3):
            for plan in itertools.combinations(candidates, length):
                if sum(group['active'] for group in plan) != 3:
                    continue
                sites = [site for group in plan for site in group['sites']]
                if len(sites) != len(set(sites)):
                    continue
                best = max(best, np.prod([group[key] for group in plan]))
                count += 1
        found = choose(candidates, len(small), 3, key)['quality']
        assert abs(found-best) < 1.e-9
        checks.append(dict(metric=key, enumerated=count, quality=best, residual=abs(found-best)))
    return checks


def run(mode, task):
    result = dict(package=importlib.metadata.version('qiskit-ibm-runtime'), task=task, devices=[])
    for device in (['torino'] if mode == 'smoke' else DEVICES):
        pairs, edges, info = load_device(device)
        info['verification'] = cross_check(pairs, edges, task)
        if mode == 'smoke':
            pairs = pairs[:18]
            edges = {edge: data for edge, data in edges.items() if max(edge) < len(pairs)}
        width = len(pairs)
        groups = list(options(pairs, edges, task))
        direct = sorted([group['quality'] for group in groups if not group['gates']], reverse=True)
        info['models'] = []
        for bits in [width//3, width//2, (2*width)//3]:
            base = np.prod(direct[:bits])
            models = dict(inputs=bits, width=width, direct=base)
            for name, key, limit in [('two', 'quality', 2), ('three', 'quality', 3), ('robust', 'guaranteed', 3)]:
                chosen = choose([group for group in groups if len(group['sites']) <= limit], width, bits, key)
                offset = 0. if task == 'parity' else 2.**(-bits)
                chosen['variance_gain'] = (chosen['quality']-offset)/(base-offset)
                assert chosen['variance_gain'] >= 1.-1.e-7
                models[name] = chosen
            assert models['three']['quality']+1.e-7 >= max(models['two']['quality'], models['robust']['quality'])
            print(device, bits, 'direct', round(base, 5), 'gains',
                  [round(models[name]['variance_gain'], 4) for name in ['two', 'three', 'robust']],
                  'robust blocks', dict(models['robust']['blocks']), flush=True)
            info['models'].append(models)
        print(info['verification'], flush=True)
        result['devices'].append(info)
    save_result('placement' if task == 'all' else 'parity_placement', mode, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    parser.add_argument('--task', choices=['all', 'parity'], default='all')
    arguments = parser.parse_args()
    run(arguments.mode, arguments.task)
