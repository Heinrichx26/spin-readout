import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'article'/'figures'
BLUE = '#125A89'
ORANGE = '#B7461D'
GREEN = '#087965'
INK = '#192930'
mpl.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans',
                     'font.size': 7.3, 'axes.labelsize': 8, 'mathtext.fontset': 'dejavusans',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65,
                     'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'xtick.major.size': 2.4,
                     'ytick.major.size': 2.4, 'xtick.major.width': .6, 'ytick.major.width': .6,
                     'xtick.major.pad': 2, 'ytick.major.pad': 2, 'lines.solid_capstyle': 'round'})


def load(name, mode):
    return json.loads((ROOT/'results'/f'{name}_{mode}.json').read_text(encoding='utf8'))


def finish(figure, name, mode):
    folder = OUTPUT if mode == 'full' else ROOT/'results'/'submission'/'smoke'
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder/f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(figure)


def connectivity(mode):
    summary = load('connectivity', mode)
    figure, (left, right) = plt.subplots(1, 2, figsize=(3.48, 1.85), gridspec_kw={'width_ratios': [1, .98]})
    figure.subplots_adjust(left=.122, right=.975, bottom=.245, top=.84, wspace=.85)
    sizes = np.arange(6, 17, 2)
    for item in summary['ladders']:
        if item['sites'] >= 6:
            assert item['path']+1 == item['cycle'] == item['sites']//2
    for axis, label in [(left, '(a)  Chains'), (right, '(b)  Devices')]:
        axis.set_title(label, loc='left', pad=5, fontsize=7.4, fontweight='bold')
        axis.set_axisbelow(True)
    retained = sizes - (sizes+3)//4
    assert load('selection', mode)['chain_inputs'] == retained[1]
    left.axvline(8, color='#CBD5D7', lw=.6, zorder=0)
    left.plot(sizes, retained, '^-', color=GREEN, lw=1, ms=3.4)
    left.plot(sizes, sizes/2, 'o-', color=BLUE, lw=1.1, ms=3.3)
    left.plot(sizes, sizes/2-1, 's--', color=ORANGE, lw=1.05, ms=3.0)
    left.set(xlim=(5.1, 22.6), ylim=(1.25, 12.85), xticks=[6, 8, 12, 16], yticks=[2, 4, 6, 8, 10, 12])
    left.set_ylabel('Protected inputs', labelpad=1.5)
    left.set_xlabel('Sites', labelpad=2.5)
    for name, level, color in [('Filter', 12, GREEN), ('Ring', 8.38, BLUE), ('Path', 6.62, ORANGE)]:
        left.text(16.85, level, name, va='center', fontsize=6.8, color=color)
    records = sorted(summary['devices'], key=lambda item: item['inputs'])
    for index, item in enumerate(records):
        optimum = item['inputs']
        free = item['sites']//2
        right.plot([optimum, free], [index, index], color='#94A4AB', lw=1.15)
        right.plot(free, index, 'o', ms=3.9, color=INK, mfc='white', mew=.78)
        right.plot(optimum, index, 'o', ms=4, color=BLUE)
    right.set(xlim=(48, 81), ylim=(-.58, len(records)-.42), xticks=[50, 60, 70, 80],
              yticks=range(len(records)), yticklabels=[row['device'].title() for row in records])
    right.set_xlabel('Protected inputs', labelpad=2.5)
    right.tick_params(axis='y', length=0, pad=2, labelsize=6.9)
    right.spines.left.set_visible(False)
    right.grid(axis='x', lw=.45, color='#DFE4E4')
    finish(figure, 'connectivity', mode)


def transition(mode):
    data = load('transition', mode)
    figure, (left, right) = plt.subplots(1, 2, figsize=(3.48, 1.84))
    figure.subplots_adjust(left=.126, right=.974, top=.845, bottom=.233, wspace=.52)
    for axis, label in [(left, '(a)   Finite registers'), (right, '(b)   Large registers')]:
        axis.set_title(label, loc='left', pad=5, fontsize=7.4, fontweight='bold')
        axis.set_xlabel(r'Rate $n/m$', labelpad=2.5)
        axis.set_axisbelow(True)
        axis.grid(axis='y', lw=.4, color='#DFE4E4')
    sizes = sorted({row['outputs'] for row in data['envelopes']})
    for size, color, style in zip(sizes, [ORANGE, BLUE], ['--', '-']):
        rows = [row for row in data['envelopes'] if row['outputs'] == size]
        rates = [row['bits']/size for row in rows]
        lower = [row['lower'] for row in rows]
        upper = [row['upper'] for row in rows]
        left.fill_between(rates, lower, upper, color=color, alpha=.26, lw=0)
        left.plot(rates, lower, color=color, lw=.94, ls=style)
        left.plot(rates, upper, color=color, lw=.94, ls=style)
    left.set(xlim=(.27, .67), ylim=(-.025, 1.035), xticks=[.3, .4, .5, .6], yticks=[0, .5, 1])
    left.set_ylabel(r'Posterior collision $Q_*$', labelpad=1.7)
    left.text(.285, .15, f'$m={sizes[1]}$', color=BLUE, fontsize=6.65)
    left.text(.65, .84, f'$m={sizes[0]}$', color=ORANGE, ha='right', fontsize=6.65)
    for key, color, style in [('precision', BLUE, '-'), ('guess', ORANGE, '--')]:
        right.plot([row['rate'] for row in data['exponents']], [row[key] for row in data['exponents']],
                   color=color, lw=1.42, ls=style)
    right.set(xlim=(.38, 1.01), ylim=(-.008, .374), yticks=[0, .1, .2, .3], xticks=[.4, .6, .8, 1])
    right.set_ylabel('Exponent (bits)', labelpad=1.5)
    right.text(.488, .307, 'Estimation', color=BLUE, fontsize=7.05)
    right.text(.488, .232, 'Decoding', color=ORANGE, fontsize=7.05)
    for axis in (left, right):
        axis.axvline(data['capacity'], color='#748287', lw=.75, ls=(0, (1.4, 1.8)), zorder=.5)
        for ticks in (axis.xaxis, axis.yaxis):
            ticks.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
    finish(figure, 'transition', mode)


def plaquette(mode):
    data = load('plaquette', mode)
    curve = data['low_noise']['curve']
    rows = data['rows']
    figure, (left, right) = plt.subplots(1, 2, figsize=(3.48, 2.04))
    figure.subplots_adjust(left=.155, right=.975, bottom=.27, top=.793, wspace=.57)
    for axis, label in [(left, '(a)  Ideal gates'), (right, '(b)  Noisy gates')]:
        axis.set_title(label, loc='left', pad=4, fontsize=7.25, fontweight='bold')
        axis.set_axisbelow(True)
        axis.grid(axis='y', lw=.4, color='#DFE4E4')
        axis.minorticks_off()
    for name, color, style, label in [('repeat', ORANGE, '--', 'Repetition'), ('cycle', BLUE, '-', 'Shared checks')]:
        left.loglog([row['p'] for row in curve], [row[name] for row in curve], color=color,
                    lw=1.38, ls=style, label=label)
    left.set(xlim=(.00084, .078), ylim=(2.6e-5, 1.08), xticks=[.001, .01], yticks=[1.e-4, .01, 1])
    left.minorticks_off()
    left.set_ylabel(r'Excess $B/2-1$', labelpad=1.1)
    left.set_xlabel(r'Flip probability $p$', labelpad=2)
    left.set_yticklabels([r'$10^{-4}$', r'$10^{-2}$', '1'])
    left.text(.00145, .087, r'$\propto p$', color=ORANGE, fontsize=7.3)
    left.text(.008, .00022, r'$\propto p^2$', color=BLUE, fontsize=7.3)
    for key, color, style in [('repetition', ORANGE, '--'), ('general', BLUE, '-')]:
        grid = [row['gamma']/data['flip'] for row in rows]
        saving = [100*(1-row[key]['mixture']/row['direct']) for row in rows]
        right.plot(grid, saving, color=color, lw=1.38, ls=style)
        mark = grid.index(data['noise']/data['flip'])
        right.plot(grid[mark], saving[mark], 'o', color=color, mec='white', mew=.6, ms=4.4)
    right.set(xlim=(-.03, 2.04), ylim=(-.5, 24), xticks=[0, 1, 2], yticks=[0, 10, 20])
    right.set_ylabel('Variance saving (%)', labelpad=1.7)
    right.set_xlabel(r'Noise ratio $\gamma/p$', labelpad=4.5)
    figure.legend(loc='upper center', bbox_to_anchor=(.55, 1.004), ncol=2, frameon=False,
                  fontsize=7.15, borderpad=.08, handlelength=2.3, handletextpad=.55, columnspacing=1.45)
    finish(figure, 'plaquette', mode)


def layouts(mode):
    data = load('circuit_check', mode)['rows']
    rows = [row for row in data if row['bits'] == 2*row['width']//3]
    rows.sort(key=lambda row: row['three']['saving_direct'])
    figure, axis = plt.subplots(figsize=(3.48, 2.28))
    figure.subplots_adjust(left=.237, bottom=.194, right=.954, top=.858)
    for position, row in enumerate(rows):
        ratios = [100*(1-row['three']['repeat_variance']/row['direct_variance']),
                  100*row['three']['saving_direct'], 100*row['robust']['saving_direct']]
        axis.plot(ratios[:2], [position+.15]*2, color='#87999F', lw=1.3, zorder=2)
        for value, color, marker, filled, shift in zip(ratios, [BLUE, ORANGE, GREEN], ['o', 's', '^'],
                                                       [False, True, True], [.15, .15, -.19]):
            axis.plot(value, position+shift, marker=marker, ms=4.05, mec=color, mew=.86,
                      mfc=color if filled else 'white', ls='none', zorder=4)
    axis.set(xlim=(-1, 81), ylim=(-.55, len(rows)-.45), xticks=[0, 20, 40, 60, 80],
             yticks=range(len(rows)), yticklabels=[row['device'].title() for row in rows])
    axis.spines.left.set_visible(False)
    axis.tick_params(axis='y', length=0, pad=4)
    axis.set_axisbelow(True)
    axis.grid(axis='x', color='#D7DFE1', lw=.48)
    axis.set_xlabel('Reduction in worst-case variance (%)', labelpad=2.2)
    for label, marker, color, face in [('Repetition', 'o', BLUE, 'white'), ('Shared checks', 's', ORANGE, ORANGE),
                                      ('Guaranteed', '^', GREEN, GREEN)]:
        axis.plot([], [], ls='none', marker=marker, mec=color, mfc=face, label=label, ms=4.2)
    figure.legend(loc='upper center', bbox_to_anchor=(.5, .989), ncol=3, frameon=False, fontsize=7.15,
                  borderpad=.05, columnspacing=1.03, handlelength=.95, handletextpad=.35)
    finish(figure, 'layouts', mode)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    arguments = parser.parse_args()
    connectivity(arguments.mode)
    transition(arguments.mode)
    plaquette(arguments.mode)
    layouts(arguments.mode)
