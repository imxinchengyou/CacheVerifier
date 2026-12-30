"""Dose-response of the joint-decision gain with independent noise draws (paper_cd §6.1).

Same data, split, noise model, thresholds and matched-error frontier as
scripts/joint_grayzone_doseresponse_causal_test.py, but 30 independent noise seeds per sigma and no
bootstrap: reports mean and SD over seeds of the verifier AUC and of the hit-rate gain at matched error.

Usage: python scripts/joint_doseresponse_seeds.py -> results/joint_doseresponse_seeds.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_grayzone_doseresponse_causal_test import (NOISE_SIGMAS, SCORED_PATH, TAU_HIGH, TRACE_PATH,  # noqa: E402
                                                     roc_auc, select_threshold_youden)

N_SEEDS = 30

trace = json.loads(Path(TRACE_PATH).read_text(encoding='utf-8'))
scored = json.loads(Path(SCORED_PATH).read_text(encoding='utf-8'))
n_total = len(trace)
gz = sorted(int(k) for k in scored)
cal, test = gz[:len(gz) // 2], gz[len(gz) // 2:]


def feats(ix):
    return (np.array([trace[i][0] for i in ix]), np.array([scored[str(i)][0] for i in ix]),
            np.array([1 if trace[i][1] else 0 for i in ix]))


cs, cv0, cy = feats(cal)
ts, tv0, ty = feats(test)
n_direct = sum(1 for r in trace if r[0] is not None and r[0] >= TAU_HIGH)
fp_direct = sum(1 for r in trace if r[0] is not None and r[0] >= TAU_HIGH and not r[1])
n_test_total = n_total - len(cal)


def outcomes(sel):
    return (n_direct + sel.sum()) / n_test_total, (fp_direct + (sel & (ty == 0)).sum()) / n_test_total


def frontier(scores):
    pts = sorted(outcomes(scores >= t)[::-1] for t in np.unique(np.percentile(scores, np.arange(1, 100, 1))))
    return [p[0] for p in pts], [p[1] for p in pts]


def gain(cv, tv):
    base_err = outcomes(tv >= select_threshold_youden(cv, cy))[1]
    sc = StandardScaler().fit(np.column_stack([cs, cv]))
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(np.column_stack([cs, cv])), cy)
    jp = clf.predict_proba(sc.transform(np.column_stack([ts, tv])))[:, 1]
    (je, jh), (be, bh) = frontier(jp), frontier(tv)
    return float(np.interp(base_err, je, jh) - np.interp(base_err, be, bh))


rows = []
for sigma in NOISE_SIGMAS:
    aucs, gains = [], []
    for seed in range(N_SEEDS if sigma > 0 else 1):
        rng = np.random.default_rng(10_000 + seed)
        sd = sigma * cv0.std()
        cv, tv = (cv0 + rng.normal(0, sd, len(cv0)), tv0 + rng.normal(0, sd, len(tv0))) if sigma > 0 else (cv0, tv0)
        aucs.append(roc_auc(tv, ty)); gains.append(gain(cv, tv))
    r = {'sigma': sigma, 'n_seeds': len(gains), 'auc_mean': float(np.mean(aucs)), 'auc_sd': float(np.std(aucs)),
         'gain_mean_pp': 100 * float(np.mean(gains)), 'gain_sd_pp': 100 * float(np.std(gains)),
         'gain_positive_share': float(np.mean(np.array(gains) > 0))}
    rows.append(r)
    print(f"sigma {sigma:4.2f}: AUC {r['auc_mean']:.3f} ± {r['auc_sd']:.3f}   gain {r['gain_mean_pp']:+.2f} ± {r['gain_sd_pp']:.2f} pp   "
          f"positive in {100 * r['gain_positive_share']:.0f}% of seeds")
Path('results/joint_doseresponse_seeds.json').write_text(json.dumps(rows, indent=1))
