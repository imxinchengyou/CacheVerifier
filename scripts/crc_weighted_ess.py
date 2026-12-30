"""Effective sample size of the weighted-conformal calibration weights in crc_v2_rq1_frontier.py
(paper_cd §5.2). Same data, split, rolling density-ratio refits, clipping and normalization;
ESS = (sum w)^2 / sum w^2 over the calibration set, one value per refit block.

Usage: python scripts/crc_weighted_ess.py -> results/crc_weighted_ess.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crc_v2_rq1_frontier as F  # noqa: E402

out = {}
for ds_name in ['search_queries_corrected', 'lmarena']:
    tf, sf = F.DATASET_FILES[ds_name]
    trace, scored = F.load_match_trace(F.CACHE_DIR / tf), F.load_scored(F.CACHE_DIR / sf)
    gz = [i for i in range(len(trace)) if i in scored]
    s = np.array([scored[i].score for i in gz])
    sim = np.array([trace[i].similarity if trace[i].similarity is not None else 0.0 for i in gz])
    feat = np.column_stack([s, sim])
    for cal_frac in (0.3, 0.5):
        n_cal = int(round(cal_frac * len(s)))
        cf, df = feat[:n_cal], feat[n_cal:]
        ess = []
        for start in range(0, len(df), F.REFIT_EVERY):
            recent = df[max(0, start - F.DRC_WINDOW):start] if start > 0 else cf[-F.DRC_WINDOW:]
            w = np.clip(F.density_ratio_fn(cf, recent)(cf), 1e-3, 1e3)
            w = w / w.mean()
            ess.append(float(w.sum() ** 2 / (w ** 2).sum()))
        key = f'{ds_name}_cf{int(cal_frac * 100)}'
        out[key] = {'n_cal': n_cal, 'n_refits': len(ess), 'ess_min': min(ess), 'ess_median': float(np.median(ess)),
                    'ess_frac_min': min(ess) / n_cal, 'ess_frac_median': float(np.median(ess)) / n_cal}
        print(f"{key}: n_cal {n_cal}, {len(ess)} refits, ESS/n median {out[key]['ess_frac_median']:.3f}, min {out[key]['ess_frac_min']:.3f}")
Path('results/crc_weighted_ess.json').write_text(json.dumps(out, indent=1))
