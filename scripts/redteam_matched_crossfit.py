"""Cross-fitted false accepts at 10% false rejects on the matched red-team test (paper_cd §4.3).

For each split, the 306 triples are halved at random; the threshold is the 10% quantile of the
correct-edit scores in one half and is applied to the other half (both directions). Reports the mean
false-accept rate on adversarial pairs and the realized false-reject rate on correct edits.

Usage: python scripts/redteam_matched_crossfit.py  -> results/redteam_matched_crossfit.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results'
N_SPLITS, SEED, N_TRIPLES, FR = 2000, 0, 306, 0.10

models = {}
for f in ['redteam_matched_eval.json', 'redteam_matched_eval_extra.json']:
    models.update(json.load(open(ROOT / f))['models'])

rng = np.random.default_rng(SEED)
halves = []
for _ in range(N_SPLITS):
    a = np.zeros(N_TRIPLES, bool)
    a[rng.permutation(N_TRIPLES)[:N_TRIPLES // 2]] = True
    halves.append(a)

out = {'n_splits': N_SPLITS, 'seed': SEED, 'target_fr': FR, 'models': {}}
for name, m in models.items():
    ax = m['axis']
    pi, ps = np.array(ax['pos_i']), np.array(ax['pos_scores'])
    ni, ns = np.array(ax['neg_i']), np.array(ax['neg_scores'])
    fa, fr = [], []
    for a in halves:
        for fit_p, ev_p, ev_n in [(a[pi], ~a[pi], ~a[ni]), (~a[pi], a[pi], a[ni])]:
            th = np.quantile(ps[fit_p], FR)
            fa.append(float((ns[ev_n] >= th).mean()))
            fr.append(float((ps[ev_p] < th).mean()))
    out['models'][name] = {'fa_at_fr10_crossfit_pct': 100 * float(np.mean(fa)),
                           'realized_fr_pct': 100 * float(np.mean(fr))}
    print(f"{name:34s} FA@FR10 {100 * np.mean(fa):5.1f}%   realized FR {100 * np.mean(fr):4.1f}%")

json.dump(out, open(ROOT / 'redteam_matched_crossfit.json', 'w'), indent=1)
