"""Frozen vs ACI thresholds on the K=2 cascade's candidate-2 stream, with matched risk targets
(paper_cd §6.3; answers the review point that the published comparison pits a frozen threshold
calibrated for error AMONG ACCEPTED hits against ACI targeting error PER REQUEST).

2 x 2 design, alpha = 5%, same rows, warm-up, step size and decision scores as
scripts/aci_online_threshold_cascade.py:
  target "request":  P(accepted and wrong)          frozen: largest-coverage warm-up threshold with
                                                    mean(acc & wrong) <= alpha;  ACI: theta += g (err - alpha)
  target "accepted": P(wrong | accepted)            frozen: as published (select_threshold_for_alpha);
                                                    ACI: theta += g (err - alpha * acc)
For the accepted-hit ACI, summing the update telescopes to
  |sum err - alpha * sum acc| <= (theta_max - theta_min) / g,
so the error among accepted requests approaches alpha as the number of accepted requests grows
(same pathwise, full-feedback caveats as the per-request version).

Usage: python scripts/aci_matched_targets.py  -> results/aci_matched_targets.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aci_online_threshold_cascade import (DATASETS, TARGET_ALPHA, WARMUP_FRACTION,  # noqa: E402
                                          collect_rows, select_threshold_for_alpha)

ALPHA, GAMMA_SCALE = TARGET_ALPHA, 0.05


def frozen_request_threshold(scores, labels, alpha):
    """Lowest warm-up threshold (most coverage) whose per-request risk mean(acc & wrong) <= alpha."""
    order = np.argsort(-scores)
    s, wrong = scores[order], labels[order] == 0
    risk = np.cumsum(wrong) / len(scores)
    ok = np.where(risk <= alpha)[0]
    return float(s[ok.max()]) if len(ok) else float(s[0]) + 1.0


def run(scores, labels, theta0, gamma, alpha, target):
    theta, acc, err, th = theta0, np.zeros(len(scores), bool), np.zeros(len(scores), bool), np.empty(len(scores))
    for t in range(len(scores)):
        a = scores[t] >= theta
        e = a and labels[t] == 0
        acc[t], err[t], th[t] = a, e, theta
        if gamma is not None:
            theta += gamma * (float(e) - alpha * (float(a) if target == 'accepted' else 1.0))
    return acc, err, th


def summarize(acc, err):
    return {'hit_rate': float(acc.mean()), 'request_error': float(err.mean()),
            'accepted_error': float(err.sum() / acc.sum()) if acc.sum() else None,
            'n_accepted': int(acc.sum()), 'n_wrong': int(err.sum())}


def main():
    out = {}
    for name, cfg in DATASETS.items():
        rows = collect_rows(cfg['trace'], cfg['scored'], cfg['rank0_threshold'])
        sims1 = np.array([r[3] for r in rows]); scores1 = np.array([r[4] for r in rows]); labels = np.array([r[5] for r in rows])
        n = len(rows)
        for joint in (False, True):
            n_warm = max(50, int(n * WARMUP_FRACTION))
            if joint:  # identical to aci_online_threshold_cascade.py --joint
                n_fit = n_warm
                while n_fit < n and labels[:n_fit].sum() < 20:
                    n_fit = min(n, n_fit + max(50, n_warm))
                X = np.column_stack([sims1, scores1])
                sc = StandardScaler().fit(X[:n_fit])
                dec = LogisticRegression(max_iter=2000).fit(sc.transform(X[:n_fit]), labels[:n_fit]).predict_proba(sc.transform(X))[:, 1]
                n_warm = n_fit
            else:
                dec = scores1
            gamma = GAMMA_SCALE * dec[:n_warm].std()
            ws, wl, ps, pl = dec[:n_warm], labels[:n_warm], dec[n_warm:], labels[n_warm:]
            key = f"{name}_{'joint' if joint else 'score'}"
            res = {'n_post_warmup': int(len(ps)), 'n_warmup': int(n_warm), 'gamma': float(gamma)}
            for target, th0 in [('request', frozen_request_threshold(ws, wl, ALPHA)),
                                ('accepted', select_threshold_for_alpha(ws, wl, ALPHA))]:
                fa, fe, _ = run(ps, pl, th0, None, ALPHA, target)
                aa, ae, th = run(ps, pl, th0, gamma, ALPHA, target)
                bound = (th.max() - th.min()) / gamma
                res[target] = {'theta0': th0, 'frozen': summarize(fa, fe), 'aci': summarize(aa, ae),
                               'aci_pathwise_bound_on_|sum err - alpha*sum(target denom)|': float(bound)}
            out[key] = res
            print(f'\n{key}  (post-warm-up n = {len(ps)}, warm-up {n_warm})')
            for target in ('request', 'accepted'):
                for m in ('frozen', 'aci'):
                    s = res[target][m]
                    ae = f"{100 * s['accepted_error']:.1f}%" if s['accepted_error'] is not None else '-'
                    print(f"  target {target:8s} {m:6s} hit {100 * s['hit_rate']:6.2f}%  per-request err {100 * s['request_error']:5.2f}%  "
                          f"among accepted {ae:>6s}  ({s['n_wrong']}/{s['n_accepted']})")
    Path('results/aci_matched_targets.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
