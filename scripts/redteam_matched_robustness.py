"""Robustness checks for the matched red-team test (paper_cd §4.1, §4.3).

1. Train/test overlap: test triples whose query_a or query_b is near-identical (all-MiniLM-L6-v2
   cosine >= 0.90) to any query in the 223-triple training pool are dropped; AUCs recomputed.
2. Case-only positives: matched correct edits that differ from query_b only in case/punctuation
   (e.g. NOT -> not) are dropped; AUCs, B* and the preregistered pass rule recomputed.
3. Per-axis AUC intervals (LmArena NLI + targeted data).
4. Forced-verification vs gray-zone vs end-to-end false accepts at each model's default threshold.

Usage: .venv/bin/python scripts/redteam_matched_robustness.py -> results/redteam_matched_robustness.json
"""
import json
import re
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / 'results'
TAU_HIGH, B, SEED = 0.97, 2000, 0
MODELS = ['off_the_shelf', 'lmarena_natural_ft', 'lmarena_ranker_adv', 'lmarena_nli_adv', 'quora_nli_adv',
          'sq_nli_adv38', 'lmarena_nli_adv_parapos', 'quora_nli_adv_parapos']

te = [t for t in json.load(open(R / 'llm_redteam_results.json'))['all_triples'] if t['similarity'] >= 0.80]
tr = [t for t in json.load(open(R / 'llm_redteam_train_pool.json'))['all_triples'] if t['similarity'] >= 0.80]
assert len(te) == 306 and len(tr) == 223
M = {}
for f in ['redteam_matched_eval.json', 'redteam_matched_eval_extra.json']:
    M.update(json.load(open(R / f))['models'])
edits = {}
for line in open(R / 'redteam_fr' / 'matched_positives.jsonl'):
    r = json.loads(line)
    if r['kind'] == 'axis':
        edits[r['i']] = r
pos_ids = M['off_the_shelf']['axis']['pos_i']
sim_pos = {i: edits[i]['sim'] for i in pos_ids}
sim_neg = {i: te[i]['similarity'] for i in range(306)}


def auc(p, n):
    p, n = np.asarray(p)[:, None], np.asarray(n)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def scores(m):
    ax = M[m]['axis']
    return dict(zip(ax['pos_i'], ax['pos_scores'])), dict(zip(ax['neg_i'], ax['neg_scores']))


def evaluate(keep_pos, keep_neg):
    """AUC, B*, AUC-B* with a 99% triple-level paired bootstrap interval, on the kept triples."""
    rng = np.random.default_rng(SEED)
    neg_ids = sorted(keep_neg)
    boots = [rng.choice(neg_ids, len(neg_ids)) for _ in range(B)]
    bstar = auc([sim_pos[i] for i in keep_pos], [sim_neg[i] for i in neg_ids])
    out = {'n_pos': len(keep_pos), 'n_neg': len(neg_ids), 'bstar': bstar, 'models': {}}
    for m in MODELS:
        P, N = scores(m)
        a = auc([P[i] for i in keep_pos], [N[i] for i in neg_ids])
        d = []
        for s in boots:
            pp = [i for i in s if i in keep_pos]
            d.append(auc([P[i] for i in pp], [N[i] for i in s]) - auc([sim_pos[i] for i in pp], [sim_neg[i] for i in s]))
        lo, hi = np.quantile(d, [0.005, 0.995])
        out['models'][m] = {'auc': a, 'minus_bstar': a - bstar, 'ci99': [float(lo), float(hi)],
                            'pass': bool(a >= 0.70 and a - bstar >= 0.10 and lo > 0)}
    return out


res = {'all': evaluate(set(pos_ids), set(range(306)))}

# 1. near-duplicates of training queries
from sentence_transformers import SentenceTransformer  # noqa: E402

enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
emb = lambda xs: enc.encode(xs, normalize_embeddings=True)  # noqa: E731
train = np.vstack([emb([t['query_a'] for t in tr]), emb([t['query_b'] for t in tr])])
near = np.maximum((emb([t['query_a'] for t in te]) @ train.T).max(1), (emb([t['query_b'] for t in te]) @ train.T).max(1))
exact = sum(1 for t in te if any(t[k].strip().lower() == u[k].strip().lower() for u in tr for k in ('query_a', 'query_b')))
keep = {i for i in range(306) if near[i] < 0.90}
res['overlap'] = {'test_triples_sharing_an_exact_query': exact, 'test_triples_near_dup_cos090': int(306 - len(keep)),
                  **evaluate({i for i in pos_ids if i in keep}, keep)}

# 2. case/punctuation-only positives
norm = lambda s: re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()  # noqa: E731
case_only = sorted(i for i in pos_ids if norm(edits[i]['edit']) == norm(te[i]['query_b']))
res['case_only'] = {'n': len(case_only), 'categories': sorted({te[i]['category'] for i in case_only}),
                    **evaluate(set(pos_ids) - set(case_only), set(range(306)))}

# 3. per-axis AUC with 95% bootstrap intervals (LmArena NLI + targeted data)
P, N = scores('lmarena_nli_adv')
rng = np.random.default_rng(SEED)
res['per_axis_lmarena_nli_adv'] = {}
for c in sorted({t['category'] for t in te}):
    ids = [i for i in range(306) if te[i]['category'] == c]
    a = auc([P[i] for i in ids if i in P], [N[i] for i in ids])
    bs = []
    for _ in range(B):
        s = rng.choice(ids, len(ids))
        bs.append(auc([P[i] for i in s if i in P], [N[i] for i in s]))
    entry = {'auc': a, 'ci95': [float(x) for x in np.quantile(bs, [0.025, 0.975])], 'n_pos': sum(i in P for i in ids), 'n_neg': len(ids)}
    if c == 'negation':
        entry['auc_without_case_only'] = auc([P[i] for i in ids if i in P and i not in case_only], [N[i] for i in ids])
    res['per_axis_lmarena_nli_adv'][c] = entry

# 4. forced-verification, gray-zone and end-to-end false accepts
gz = [i for i in range(306) if te[i]['similarity'] < TAU_HIGH]
n_direct = 306 - len(gz)
res['false_accepts'] = {'n_direct_hit': n_direct, 'n_gray_zone': len(gz), 'models': {}}
for m in ['off_the_shelf', 'lmarena_natural_ft', 'lmarena_ranker_adv', 'lmarena_nli_adv']:
    th = M[m]['threshold']
    _, N = scores(m)
    acc = sum(N[i] >= th for i in gz)
    res['false_accepts']['models'][m] = {'forced_pct': 100 * float(np.mean([N[i] >= th for i in range(306)])),
                                         'gray_zone_pct': 100 * acc / len(gz),
                                         'end_to_end_pct': 100 * (n_direct + acc) / 306}

json.dump(res, open(R / 'redteam_matched_robustness.json', 'w'), indent=1)
print(json.dumps({k: (v if k in ('false_accepts', 'per_axis_lmarena_nli_adv') else
                      {kk: vv for kk, vv in v.items() if kk != 'models'} | {m: round(x['minus_bstar'], 3) for m, x in v['models'].items()})
                  for k, v in res.items()}, indent=1))
