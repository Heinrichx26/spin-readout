import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TASKS = [('readout', 'readout', []), ('pauli_check', 'pauli', []), ('transition', 'transition', []),
         ('locality', 'locality', []), ('placement', 'parity_placement', ['--task', 'parity']),
         ('circuit_check', 'circuit_check', []), ('plaquette', 'plaquette', []), ('budget', 'budget', []),
         ('connectivity', 'connectivity', []), ('selection', 'selection', [])]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(first, second, trail):
    if isinstance(first, dict):
        if first.keys() != second.keys():
            raise ValueError(trail)
        for key, item in first.items():
            compare(item, second[key], f'{trail}/{key}')
    elif isinstance(first, list):
        for index, (left, right) in enumerate(zip(first, second, strict=True)):
            compare(left, right, f'{trail}/{index}')
    elif isinstance(first, float):
        if not math.isclose(first, second, rel_tol=1.e-8, abs_tol=1.e-10):
            raise ValueError((trail, first, second))
    elif first != second:
        raise ValueError((trail, first, second))


def run(mode):
    results = ROOT/'results'
    results.mkdir(exist_ok=True)
    dependencies = [name+'.py' for name, _, _ in TASKS]+['figures.py', 'reproduce.py']
    files = {name: digest(ROOT/'src'/name) for name in dependencies}
    if mode == 'full':
        previous = json.loads((results/'reproduction_smoke.json').read_text(encoding='utf8'))
        if previous['scripts'] != files:
            raise ValueError('Run smoke again with the current scripts')
    report = dict(scripts=files, results={})
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg')
    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder)
        (stage/'src').mkdir()
        for name in dependencies:
            shutil.copy2(ROOT/'src'/name, stage/'src'/name)
        for script, output, flags in [*TASKS, ('figures', None, [])]:
            process = subprocess.run([sys.executable, '-X', 'utf8', '-B', 'src/'+script+'.py', mode, *flags],
                                     cwd=stage, env=environment, capture_output=True, timeout=240)
            if process.returncode:
                raise RuntimeError(process.stderr.decode('utf8', errors='replace')[-1300:])
            if output:
                generated = stage/'results'/f'{output}_{mode}.json'
                reference = results/generated.name
                if mode == 'full' or reference.exists():
                    compare(json.loads(reference.read_bytes()), json.loads(generated.read_bytes()), generated.name)
                report['results'][generated.name] = digest(generated)
            print(script, mode, 'passed', flush=True)
        folder = stage/('article/figures' if mode == 'full' else 'results/submission/smoke')
        assert all((folder/name).stat().st_size > 1000 for name in ('transition.pdf', 'layouts.pdf', 'plaquette.pdf', 'connectivity.pdf'))
        if mode == 'full':
            circuits = list((stage/'results'/'circuits'/'full').glob('*/*'))
            assert len(circuits) == 6
            for generated in circuits:
                relative = generated.relative_to(stage)
                target = ROOT/relative
                if generated.suffix == '.json':
                    compare(json.loads(target.read_bytes()), json.loads(generated.read_bytes()), str(relative))
                else:
                    assert target.read_text() == generated.read_text()
    (results/f'reproduction_{mode}.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    run(parser.parse_args().mode)
