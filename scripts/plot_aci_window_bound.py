"""paper_cd §6.3 figure: the pathwise window bound eps_W = (theta_max - theta_min) / (W gamma), capped at
max(alpha, 1 - alpha), against the observed mean |window error - alpha| of ACI (results/aci_window_sweep_causal_test.json).

Usage: .venv/bin/python scripts/plot_aci_window_bound.py -> arxiv/paper_cd/figs/aci_window_bound.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / 'results/aci_window_sweep_causal_test.json').read_text())
ALPHA = 0.05
SERIES = [('search_queries_corrected', 'SearchQueries', '#257de0'), ('quora', 'Quora', '#f47230'),
          ('comcast', 'comcastcares', '#00b894')]
TEXT, MUTED, GRID = '#191919', '#666666', '#e5e5e5'

plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': TEXT,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'font.family': 'serif'})
fig, ax = plt.subplots(figsize=(5.0, 2.5))
W = np.logspace(np.log10(20), np.log10(45000), 200)
for key, name, col in SERIES:
    v = d[key]
    bound = np.minimum(v['range_width'] / (W * v['gamma']), max(ALPHA, 1 - ALPHA))
    ax.plot(W, bound, color=col, lw=1.6, label=f'{name}: bound')
    rows = v['rows']
    rows = [r for r in rows if r['aci_dev_mean'] > 0]  # a zero deviation cannot be drawn on a log axis
    ax.plot([r['T_sub'] for r in rows], [r['aci_dev_mean'] for r in rows], 'o', color=col, ms=3.5,
            mec='white', mew=0.6, label=f'{name}: observed')
ax.axhline(ALPHA, color=MUTED, lw=0.8, ls='--')
ax.text(46000, ALPHA * 1.12, r'$\alpha = 0.05$', color=MUTED, ha='right', va='bottom', fontsize=7)
ax.axhline(0.01, color=MUTED, lw=0.8, ls=':')
ax.text(46000, 0.01 * 1.12, '0.01', color=MUTED, ha='right', va='bottom', fontsize=7)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(18, 50000); ax.set_ylim(8e-5, 1.5)
ax.set_xlabel('window length $W$ (requests)')
ax.set_ylabel(r'$|\,\mathrm{window\ error} - \alpha\,|$')
ax.grid(True, which='major', color=GRID, lw=0.5); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(ncol=3, fontsize=6.5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
fig.tight_layout()
out = ROOT / 'arxiv/paper_cd/figs/aci_window_bound.pdf'
fig.savefig(out); fig.savefig(out.with_suffix('.png'), dpi=200)
print(out)
