import argparse
import json
from itertools import product

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Operator, Pauli

from placement import choose, load_device, options, scenarios
from readout import ROOT, binary_channel, save_result


def pauli_map(width, control, target):
    rotations = []
    for left, right in product('IXYZ', repeat=2):
        if left == right == 'I':
            continue
        label = ['I']*width
        label[control], label[target] = left, right
        rotations.append(Pauli(''.join(reversed(label))).to_matrix())
    return np.stack(rotations)


def check_block(group, pairs, edges):
    sites, active = group['sites'], group['active']
    width = len(sites)
    size = 2**active
    readout = binary_channel([pairs[site] for site in sites])
    effects = np.array([np.diag(row) for row in readout], dtype=complex)
    for control, target in reversed(group['gates']):
        circuit = QuantumCircuit(width)
        circuit.cx(control, target)
        unitary = Operator(circuit).data
        rotations = pauli_map(width, control, target)[:, None]
        mixed = (rotations.conj().swapaxes(-1, -2) @ effects @ rotations).mean(axis=0)
        error = edges[tuple(sorted([sites[control], sites[target]]))][0]
        effects = unitary.conj().T @ ((1-1.25*error)*effects+1.25*error*mixed) @ unitary
    effects = effects[:, :size, :size]
    kernel = effects.diagonal(axis1=1, axis2=2).real
    vertices = scenarios(sites, active, group['gates'], pairs, edges)
    weights = np.ones(1)
    for _ in group['gates']:
        weights = np.kron([3/15, 4/15, 4/15, 4/15], weights)
    reference = np.einsum('v,vyx->yx', weights, vertices)
    residual = abs(effects-np.array([np.diag(row) for row in reference])).max()
    labels = np.arange(size)
    masses = kernel.sum(axis=1)
    information = []
    for mask in range(1, size):
        signs = np.array([(-1)**((mask & word).bit_count()) for word in range(size)])
        signal = kernel @ signs
        score = np.divide(signal, masses, where=masses > 0, out=np.zeros_like(signal))
        value = score @ signal/size
        information.append(value)
        for basis in ('x', 'z'):
            circuit = QuantumCircuit(active)
            if basis == 'x':
                circuit.h(range(active))
            rotation = Operator(circuit).data
            target = rotation.conj().T @ np.diag(signs) @ rotation
            first = np.zeros_like(target)
            second = np.zeros_like(target)
            for shift in range(size):
                permuted = rotation[labels ^ shift]
                record = permuted.conj().T @ effects @ permuted
                sample = signs[shift]*score/value
                first += np.einsum('y,yij->ij', sample, record)/size
                second += np.einsum('y,yij->ij', sample**2, record)/size
            residual = max(residual, abs(first-target).max(), abs(value*second-np.eye(size)).max())
    residual = max(residual, abs(min(information)-group['quality']))
    assert residual < 1.e-10
    return float(residual)


def export(placement, width, folder, seed, edges):
    generator = np.random.default_rng(seed)
    folder.mkdir(exist_ok=True, parents=True)
    inputs = [site for block in placement for site in block['sites'][:block['active']]]
    occupied = [site for block in placement for site in block['sites']]
    assert len(occupied) == len(set(occupied))
    shift = generator.integers(0, 2, size=len(inputs)).tolist()
    manifest = dict(data_sites=inputs, flips=shift, seed=seed, occupied=occupied,
                    classical_index='physical site number', settings=[])
    for basis in ('x', 'z'):
        circuit = QuantumCircuit(width, width)
        if basis == 'x':
            circuit.h(inputs)
        for site, flip in zip(inputs, shift):
            if flip:
                circuit.x(site)
        for block in placement:
            for control, target in block['gates']:
                pair = (block['sites'][control], block['sites'][target])
                assert tuple(sorted(pair)) in edges
                circuit.cx(*pair)
        depth = circuit.depth(filter_function=lambda operation: len(operation.qubits) == 2)
        assert depth <= 2
        circuit.measure(occupied, occupied)
        filename = folder/f'{basis}.qasm'
        qasm2.dump(circuit, str(filename))
        loaded = qasm2.load(str(filename))
        assert loaded.count_ops() == circuit.count_ops()
        manifest['settings'].append(dict(axis=basis, two_qubit_depth=depth, gates=dict(circuit.count_ops())))
    (folder/'labels.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest['settings']


def run(mode):
    previous = json.loads((ROOT/'results'/f'parity_placement_{mode}.json').read_text(encoding='utf8'))
    rows = []
    checked = []
    for device in previous['devices']:
        name = device['device']
        pairs, edges, info = load_device(name)
        assert info['sha256'] == device['sha256']
        width = device['models'][0]['width']
        edges = {edge: value for edge, value in edges.items() if max(edge) < width}
        groups = list(options(pairs[:width], edges, 'parity'))
        repeating = [group for group in groups if group['active'] == 1]
        selected = set()
        for model in device['models']:
            bits = model['inputs']
            row = dict(device=name, bits=bits, width=width, direct_variance=2/model['direct'])
            for case, metric in [('three', 'quality'), ('robust', 'guaranteed')]:
                base = choose(repeating, width, bits, metric)
                plan = model[case]
                for block in plan['placement']:
                    selected.add((tuple(block['sites']), block['active'], tuple(map(tuple, block['gates']))))
                assert base['upper'] <= plan['quality']+1.e-7
                row[case] = dict(variance=2/plan['quality'], repeat_variance=2/base['quality'],
                                 repeat_upper=base['upper'], repeat_blocks=base['blocks'],
                                 saving_direct=1-model['direct']/plan['quality'],
                                 saving_repeat=1-base['quality']/plan['quality'])
                if name == 'torino' and bits == device['models'][-1]['inputs']:
                    folder = ROOT/'results'/'circuits'/mode/f'{name}_{bits}_{case}'
                    row[case]['export'] = export(plan['placement'], width, folder, 91821, edges)
            rows.append(row)
        for block in groups:
            if (block['sites'], block['active'], block['gates']) in selected:
                checked.append(check_block(block, pairs, edges))
    summary = {}
    for case in ('three', 'robust'):
        for comparison in ('direct', 'repeat'):
            savings = [row[case][f'saving_{comparison}'] for row in rows]
            summary[f'{case}_{comparison}'] = dict(median=np.median(savings), minimum=min(savings),
                                                  maximum=max(savings), improved=int(np.count_nonzero(np.asarray(savings) > 1.e-7)))
    print('blocks', len(checked), 'maximum residual', max(checked))
    print(summary)
    print(next(row for row in rows if 'export' in row['robust']))
    save_result('circuit_check', mode, dict(rows=rows, summary=summary, blocks=len(checked), max_error=max(checked)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
