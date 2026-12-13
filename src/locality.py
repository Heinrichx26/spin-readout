import argparse
import itertools
from collections import Counter

import numpy as np
from scipy.linalg import hadamard

from readout import binary_channel, collision, exact_codes, save_result


def verify_two_bases(bits, generator):
    size = 2**bits
    output = binary_channel(generator.uniform(.01, .4, (bits+1, 2)))
    codes, values = exact_codes(output, size)
    kernel = output[:, codes[values.argmax()]]
    cost = 2*(size-1)/(size*collision(kernel)-1)
    parity = np.array([[(-1)**((index & word).bit_count()) for word in range(size)]
                       for index in range(1, size)])
    rotations = [np.eye(size), hadamard(size)/np.sqrt(size)]
    targets = np.stack([rotation.T @ np.diag(sign) @ rotation for rotation in rotations for sign in parity])
    first = np.zeros_like(targets)
    second = np.zeros_like(targets)
    maps = 0
    labels = np.arange(size)
    for columns in itertools.permutations(range(1, size), bits):
        image = np.zeros(size, dtype=int)
        for index, column in enumerate(columns):
            image ^= column*((labels >> index) & 1)
        if len(set(image)) != size:
            continue
        for shift in labels:
            channel = kernel[:, image ^ shift]
            for rotation in rotations:
                effects = np.einsum('yx,xi,xj->yij', channel, rotation, rotation, optimize=True)
                responses = np.einsum('yij,pji->yp', effects, targets, optimize=True)
                scores = responses*cost/channel.sum(axis=1)[:, None]
                first += np.einsum('yp,yij->pij', scores, effects, optimize=True)
                second += np.einsum('yp,yij->pij', scores**2, effects, optimize=True)
                maps += 1
    errors = [abs(first/maps-targets).max(), abs(second/(maps*cost)-np.eye(size)).max()]
    assert max(errors) < 1.e-10
    return dict(bits=bits, choices=maps, cost=cost, mean_error=errors[0], relative_second_error=errors[1])


def outer_code():
    generator = 0b111010001
    words = [0]
    for position in range(7):
        words.extend([word ^ (generator << position) for word in words])
    minimum = min(word.bit_count() for word in words[1:])
    assert minimum == 5
    decoded = {}
    for number in range(3):
        for locations in itertools.combinations(range(15), number):
            flip = sum(1 << location for location in locations)
            for value, word in enumerate(words):
                assert (word ^ flip) not in decoded
                decoded[word ^ flip] = value
    return dict(length=15, dimension=7, distance=minimum, corrected=len(decoded))


def interleave(length, generator):
    lanes = 15
    width = 3*length
    sites = lanes*width
    labels = [(lane, column) for column in range(width) for lane in range(lanes)]
    initial = labels.copy()
    gates = []
    depth = 0

    def swap(left):
        right = left+1
        gates.extend([(left, right), (right, left), (left, right)])
        labels[left], labels[right] = labels[right], labels[left]

    for layer in range(sites):
        active = False
        for left in range(layer % 2, sites-1, 2):
            if labels[left] > labels[left+1]:
                active = True
                swap(left)
        depth += 3*int(active)
    assert labels == sorted(initial)
    routing = len(gates)
    matrix = generator.integers(0, 2, size=(length, width-length))
    for layer in range(width):
        adds = False
        for lane in range(lanes):
            for offset in range(layer % 2, width-1, 2):
                left = lane*width+offset
                first, second = labels[left][1], labels[left+1][1]
                if first < length <= second and matrix[first, second-length]:
                    gates.append((left, left+1))
                    adds = True
                swap(left)
        depth += 3+int(adds)
    signals = [1 << (lane*length+column) if column < length else 0 for lane, column in initial]
    for control, target in gates:
        assert abs(target-control) == 1
        signals[target] ^= signals[control]
    for position, (lane, column) in enumerate(labels):
        if column < length:
            expected = 1 << (lane*length+column)
        else:
            expected = sum(1 << (lane*length+index) for index in range(length) if matrix[index, column-length])
        assert signals[position] == expected
    responses = [1 << site for site in range(sites)]
    histogram = Counter()
    masks = [((1 << width)-1) << (lane*width) for lane in range(lanes)]
    for control, target in reversed(gates):
        for error in [responses[control], responses[target], responses[control] ^ responses[target]]:
            damaged = sum(bool(error & mask) for mask in masks)
            assert 1 <= damaged <= 2
            histogram[damaged] += 1
        responses[control] ^= responses[target]
    return dict(columns=length, payload=7*length, width=sites, depth=depth, routing_gates=routing,
                late_gates=len(gates), tested=sum(histogram.values()), damaged_lanes=dict(histogram))


def run(mode):
    generator = np.random.default_rng(618057)
    result = dict(seed=618057, outer=outer_code(), two_bases=[], circuits=[])
    for bits in ([2] if mode == 'smoke' else [1, 2, 3]):
        result['two_bases'].append(verify_two_bases(bits, generator))
    for length in ([2] if mode == 'smoke' else [2, 4, 8, 16]):
        result['circuits'].append(interleave(length, generator))
    print(result)
    save_result('locality', mode, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
