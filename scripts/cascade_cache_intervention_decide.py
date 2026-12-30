"""Apply the preregistered decision rules of direction 80 to results/cascade_cache_intervention.json."""
import json
from pathlib import Path

import numpy as np

R = json.loads((Path(__file__).resolve().parents[1] / 'results/cascade_cache_intervention.json').read_text())
E = R['experiments']
print(f"E0 vs HNSW trace: rank-1 agreement {R['agreement_with_hnsw_rank1']:.3f}, median |sim diff| {R['median_abs_sim_diff_rank1']:.4f}\n")

verdicts = {}
for o in ['O1', 'O2']:
    d0 = E['E0'][o]['delta']
    f0 = E['E0'][o]['first10']
    d1 = np.mean([E[f'E1_s{s}'][o]['delta'] for s in range(3)])
    d2 = np.mean([E[f'E2_s{s}'][o]['delta'] for s in range(3)])
    e3 = {m: np.mean([E[f'E3_m{m}_s{s}'][o]['last50'] for s in range(3)]) for m in ['1000', '3000', '6000', '12000', 'all']}
    print(f'{o}: E0 first10 {f0:.3f} last50 {E["E0"][o]["last50"]:.3f} delta0 {d0:+.3f} (n first10 {E["E0"][o]["n_first10"]}, last50 {E["E0"][o]["n_last50"]})')
    print(f'    E1 shuffled delta {d1:+.3f} ({d1 / d0:.2f} x delta0)   seeds ' + ', '.join(f"{E[f'E1_s{s}'][o]['delta']:+.3f}" for s in range(3)))
    print(f'    E2 fixed-cache delta {d2:+.3f} ({d2 / d0:.2f} x delta0)   seeds ' + ', '.join(f"{E[f'E2_s{s}'][o]['delta']:+.3f}" for s in range(3)))
    print('    E3 late requests, rate by cache size m: ' + ', '.join(f'{m}: {v:.3f}' for m, v in e3.items())
          + f'   (E0 first10 = {f0:.3f})')
    cache = d1 >= 0.5 * d0 and d2 <= 0.25 * d0 and e3['1000'] <= f0 + 0.15
    order = d1 <= 0.25 * d0 and d2 >= 0.5 * d0
    verdicts[o] = 'cache state' if cache else 'ordering' if order else 'mixed'
    print(f'    -> {verdicts[o]}\n')
    for name in ['E0', 'E1_s0', 'E2_s0']:
        print(f'    {name:6s} 6k bins: ' + ' '.join(f"{b['rate']:.2f}({b['n']})" if b['rate'] is not None else '-' for b in E[name][o]['bins_6k']))
    print()
print('VERDICT:', verdicts['O1'] if verdicts['O1'] == verdicts['O2'] else f'inconsistent {verdicts}')
