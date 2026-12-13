import argparse
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / 'results'


def matchings(edges):
    yield ()
    for index, (left, right) in enumerate(edges):
        remaining = [pair for pair in edges[index+1:] if not (left | right) & (pair[0] | pair[1])]
        for rest in matchings(remaining):
            yield ((left, right),) + rest


def check_graph(sites, edges):
    full = (1 << sites) - 1
    vertices = [1 << index for index in range(sites)]
    layers = list(matchings(edges))
    neighbors = {vertex: [] for vertex in vertices}
    for left, right in edges:
        neighbors[left].append(right)
        neighbors[right].append(left)

    def grow(marked, layer):
        return marked | sum(left | right for left, right in layer if (left | right) & marked)

    broadcast = 0
    for initial in range(full+1):
        first = {grow(initial, layer) for layer in layers}
        if any(grow(marked, layer) == full for marked in first for layer in layers):
            broadcast |= 1 << initial

    paths = set()

    def extend(last, used):
        paths.add(used)
        if used.bit_count() < 4:
            for new in neighbors[last]:
                if not new & used:
                    extend(new, used | new)

    for vertex in vertices:
        extend(vertex, vertex)

    @lru_cache(None)
    def cover(mask):
        if not mask:
            return 0
        return 1 + min(cover(mask ^ part) for part in paths if part & mask == part and part & (mask & -mask))

    placements_hitting = [sum(1 << placement for placement in range(full+1) if difference & placement)
                          for difference in range(full+1)]
    inverse = []
    for layer in layers:
        for signs in product((False, True), repeat=len(layer)):
            gates = [(left, right) if sign else (right, left) for (left, right), sign in zip(layer, signs)]
            inverse.append([bits ^ sum(target for control, target in gates if control & bits)
                            for bits in range(full+1)])
    possible = 0
    for first in inverse:
        for second in inverse:
            feasible = (1 << (full+1)) - 1
            for output in vertices:
                feasible &= placements_hitting[first[second[output]]]
            possible |= feasible
    assert possible == broadcast, (sites, edges, possible ^ broadcast)
    protected = sites - min(mask.bit_count() for mask in range(full+1) if broadcast >> mask & 1)
    assert protected == sites - cover(full)
    return protected


def check_cube(sites):
    vertices = range(1 << sites)
    solutions = []
    for chosen in combinations(vertices, 1 << (sites-1)):
        support = set(chosen)
        if any(vertex ^ (1 << index) in support for vertex in chosen for index in range(sites)):
            continue
        assert all(sum(vertex ^ (1 << index) in support for index in range(sites)) == sites
                   for vertex in vertices if vertex not in support)
        solutions.append(chosen)
    expected = [tuple(vertex for vertex in vertices if vertex.bit_count() % 2 == parity) for parity in (0, 1)]
    assert solutions == expected
    return len(solutions)


def chain_counts():
    histogram = [0]*9
    for error in range(256):
        if (error & 15).bit_count() % 2 == 0 and (error >> 4).bit_count() % 2 == 0:
            histogram[error.bit_count()] += 1
    assert histogram == [1, 0, 12, 0, 38, 0, 12, 0, 1]
    return histogram


def collision_check(sites, rates):
    dimension = 1 << (sites-1)
    words = np.arange(2*dimension)
    weights = np.array([int(word).bit_count() for word in words])
    distances = weights[words[:, None] ^ words]
    books = np.array(list(combinations(words, dimension)))
    neighbors = (distances[books] == 1).sum(axis=1)
    inside = np.zeros_like(neighbors, dtype=bool)
    np.put_along_axis(inside, books, True, axis=1)
    slopes = np.where(inside, 2*neighbors, np.maximum(neighbors-1, 0)).sum(axis=1)
    assert slopes.min() == dimension*(sites-1) and (slopes == slopes.min()).sum() == 2
    price = (sites-1)/sites
    rows = []
    for rate in rates:
        channel = rate**distances * (1-rate)**(sites-distances)
        masses = channel[books].sum(axis=1)
        collision = (channel[books]**2).sum(axis=1) / masses
        risk = np.minimum(masses-collision, price*masses).sum(axis=1) / dimension
        bound = (sites-1)*rate*(1-rate)**sites/(1+(sites-1)*rate)
        assert risk.min() >= bound-1.e-13
        rows.append(dict(rate=rate, minimum=float(risk.min()), bound=bound))
    return dict(sites=sites, books=len(books), slope=sites-1, rows=rows)


def local_certificate():
    for excess in range(-1, 9):
        cost = min(4*max(excess, 0), 3*(excess+1))
        assert 4*cost >= 9*excess + (8-excess)*(excess % 2)
    for origins in range(1, 5):
        for sites in range(origins, 2*origins+3):
            required = 2*sites-5*origins
            if required <= 0 or (origins, sites) == (3, 8):
                continue
            discount = min(1, 3*sites/(4*(sites-1)))
            assert discount*(sites+1-2**origins) >= required


def coherent_check(count, rates):
    rng = np.random.default_rng(4491)
    indices = np.arange(256)
    weights = np.array([int(word).bit_count() for word in indices])
    distance = weights[indices[:, None] ^ indices]
    channels = [rate**distance * (1-rate)**(8-distance) for rate in rates]
    minima = np.full(len(rates), np.inf)
    schedules = (((0, 1), (4, 5), (2, 3), (6, 7)), ((0, 2), (1, 3), (4, 6), (5, 7)))
    overlaps = (((0, 1), (4, 5), (2, 3), (6, 7)), ((0, 4), (1, 3), (5, 7), (2, 6)))
    initial = np.eye(256, dtype=complex)[:, (indices & 136) == 0]
    for trial in range(count):
        encoder = initial.reshape((2,)*8 + (64,))
        for layer in (schedules if trial % 2 == 0 else overlaps):
            for pair in layer:
                random = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
                unitary = np.linalg.qr(random)[0]
                moved = np.moveaxis(encoder, pair, (0, 1))
                rotated = (unitary @ moved.reshape(4, -1)).reshape(moved.shape)
                encoder = np.moveaxis(rotated, (0, 1), pair)
        encoder = encoder.reshape(256, 64)
        gram = encoder @ encoder.conj().T
        squared = np.abs(gram)**2
        for index, channel in enumerate(channels):
            mass = channel @ gram.diagonal().real
            purity_mass = ((channel @ squared)*channel).sum(axis=1) / mass
            risk = np.minimum(mass-purity_mass, .75*mass).sum()/64
            rate = rates[index]
            bound = 6*rate*(1-rate)**8/(1+7*rate)
            assert risk >= bound-1.e-12
            minima[index] = min(minima[index], risk/bound)
    return dict(circuits=count, rates=rates, min_ratios=minima.tolist())


def run(mode):
    RESULTS.mkdir(exist_ok=True)
    if mode == 'full' and not (RESULTS/'selection_smoke.json').exists():
        run('smoke')
    grids = []
    for sites in range(2, 6 if mode == 'full' else 5):
        links = list(combinations([1 << index for index in range(sites)], 2))
        counts = [0]*sites
        for mask in range(1 << len(links)):
            edges = [edge for index, edge in enumerate(links) if mask >> index & 1]
            counts[check_graph(sites, edges)] += 1
        grids.append(dict(sites=sites, graphs=sum(counts), by_inputs=counts))
    chain = check_graph(8, [(1 << index, 2 << index) for index in range(7)])
    assert chain == 6
    local_certificate()
    rates = [1/10000, 0.01624, 1/8, 1/2] if mode == 'full' else [0.01624]
    record = dict(graphs=grids, chain_inputs=chain, accepted_by_weight=chain_counts(),
                  parity_classes=[check_cube(sites) for sites in (2, 3, 4)],
                  half_codes=[collision_check(sites, rates) for sites in range(2, 5 if mode == 'full' else 4)],
                  coherent=coherent_check(64 if mode == 'full' else 2, rates))
    (RESULTS/f'selection_{mode}.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf8')
    print(record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
