import argparse
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from placement import DEVICES, load_device
from readout import save_result


def paths(center_pairs):
    adjacent = defaultdict(set)
    for source, left, right in center_pairs:
        for endpoint in (left, right):
            adjacent[endpoint].add(source)
            adjacent[source].add(endpoint)
    unused = set(adjacent)
    components = []
    while unused:
        first = min(unused, key=lambda site: (len(adjacent[site]), site))
        route = [first]
        unused.remove(first)
        while adjacent[route[-1]] & unused:
            site = min(adjacent[route[-1]] & unused)
            route.append(site)
            unused.remove(site)
        ring = first in adjacent[route[-1]]
        if ring and route[0] in {triple[0] for triple in center_pairs}:
            route = route[1:]+route[:1]
        assert (ring and len(route) >= 6 and len(route) % 2 == 0) or (not ring and len(route) % 2 == 1)
        components.append(dict(ring=ring, route=route))
    return components


def check_schedule(sites, links, components):
    layers = [[], []]
    for block in components:
        route = block['route']
        for index in range(1, len(route), 2):
            layers[0].append((route[index], route[index-1]))
            layers[1].append((route[index], route[(index+1) % len(route)]))
    data = [control for control, target in layers[0]]
    columns = {control: 1 << control for control in data}
    for layer in layers:
        assert len(set(site for pair in layer for site in pair)) == 2*len(layer)
        for control, target in layer:
            assert 0 <= target < sites and tuple(sorted((control, target))) in links and target not in data
            columns[control] |= 1 << target
    assert all(column.bit_count() == 3 for column in columns.values())
    assert all((first ^ second).bit_count() >= 3 for first, second in combinations(columns.values(), 2))
    return layers


def pack(sites, links):
    adjacent = [set() for site in range(sites)]
    for left, right in links:
        adjacent[left].add(right)
        adjacent[right].add(left)
    triples = [(source, left, right) for source in range(sites)
               for left, right in combinations(sorted(adjacent[source]), 2)]
    if not triples:
        return dict(inputs=0, upper=0, components=[], layers=[[], []])
    pairs = {pair: index for index, pair in enumerate(sorted({triple[1:] for triple in triples}))}
    matrix = np.zeros((sites+len(pairs), len(triples)))
    for index, (source, left, right) in enumerate(triples):
        matrix[source, index] = 2
        matrix[[left, right, sites+pairs[left, right]], index] = 1
    limits = np.r_[np.full(sites, 2), np.ones(len(pairs))]
    constraint = LinearConstraint(csc_matrix(matrix), 0, limits)
    fit = milp(-np.ones(len(triples)), integrality=1, bounds=Bounds(0, 1), constraints=constraint,
               options={'mip_rel_gap': 0., 'time_limit': 45.})
    if not fit.success:
        raise RuntimeError(fit.message)
    chosen = np.rint(fit.x).astype(int)
    assert np.all(matrix @ chosen <= limits)
    selected = [triples[index] for index in np.flatnonzero(chosen)]
    components = paths(selected)
    layers = check_schedule(sites, links, components)
    assert len(layers[0]) == len(selected) and abs(-fit.mip_dual_bound-len(selected)) < 1.e-7
    return dict(inputs=len(selected), upper=round(-fit.mip_dual_bound), components=components, layers=layers)


def matchings(edges):
    yield ()
    for position, edge in enumerate(edges):
        later = [pair for pair in edges[position+1:] if not set(pair).intersection(edge)]
        for tail in matchings(later):
            yield (edge, *tail)
            yield (edge[::-1], *tail)


def verify_ladder(columns):
    sites = 2*columns
    links = [(index, index+columns) for index in range(columns)]
    links += [(index, index+1) for index in range(sites-1) if (index+1) % columns]
    wires = np.arange(1 << sites, dtype=np.int32)
    sizes = np.bitwise_count(wires)
    patterns = list(matchings(links))
    permutation = np.tile(wires, (len(patterns), 1))
    masks = np.zeros(len(patterns), dtype=int)
    for index, layer in enumerate(patterns):
        for control, target in layer:
            permutation[index] ^= ((wires >> control) & 1) << target
            masks[index] |= 1 << links.index(tuple(sorted((control, target))))
    best = np.zeros(1 << len(links), dtype=int)
    for index in range(len(patterns)):
        possible = sizes[permutation[:, permutation[index]]] >= 3
        possible[:, 0] = True
        for site in range(sites):
            stride = 1 << site
            groups = possible.reshape(len(patterns), -1, 2, stride)
            groups[:, :, 1] &= groups[:, :, 0]
        np.maximum.at(best, masks | masks[index], (possible*sizes).max(axis=1))
    for edge in range(len(links)):
        groups = best.reshape(-1, 2, 1 << edge)
        groups[:, 1] = np.maximum(groups[:, 0], groups[:, 1])
    for mask, optimum in enumerate(best):
        available = {pair for index, pair in enumerate(links) if mask & (1 << index)}
        assert pack(sites, available)['inputs'] == optimum, (columns, mask, optimum)
    perimeter = (1 << len(links))-1
    for edge in range(1, columns-1):
        perimeter ^= 1 << edge
    summary = dict(sites=sites, graphs=len(best), schedules=len(patterns)**2,
                   cycle=int(best[perimeter]), path=int(best[perimeter ^ 1]),
                   histogram=np.bincount(best).tolist())
    print(summary, flush=True)
    return summary


def run(mode):
    tested = [verify_ladder(columns) for columns in ([2, 3] if mode == 'smoke' else [2, 3, 4])]
    devices = []
    for name in (['torino'] if mode == 'smoke' else DEVICES):
        pairs, edges, metadata = load_device(name)
        solution = pack(len(pairs), set(edges))
        records = dict(device=name, sites=len(pairs), edges=len(edges), sha256=metadata['sha256'], **solution)
        devices.append(records)
        print(name, len(pairs), len(edges), solution['inputs'], solution['upper'], flush=True)
    save_result('connectivity', mode, dict(ladders=tested, devices=devices))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
