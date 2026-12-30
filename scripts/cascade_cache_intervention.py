"""Direction 80 (RESEARCH_PROPOSAL, preregistered 2026-12-30): does the LmArena cascade's
candidate-2 correct-rate climb (paper_cd §6.2) come from cache state or from the stream's ordering?

Brute-force top-2 cosine neighbours of every request under different cache constructions:
  E0  original order, cache = all earlier requests                     (reproduction)
  E1  random permutation (3 seeds), cache = all earlier in that order  (same growth, order removed)
  E2  fixed random 20,000-request cache, self excluded (3 seeds)        (no growth, original order kept)
  E3  original positions >= 30,000, cache = Bernoulli subsample of earlier requests with expected size m
      (m in 1k/3k/6k/12k/all; 3 seeds)                                  (growth speed changed, requests fixed)

Outcomes (labels only, no verifier):
  O1 = P(rank-1 correct | rank-1 sim in [0.80, 0.97))
  O2 = P(rank-2 correct | rank-1 in gray zone and wrong, rank-2 in gray zone)

Usage: .venv/bin/python -u scripts/cascade_cache_intervention.py   -> results/cascade_cache_intervention.json
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/lmarena.jsonl'
TRACE = ROOT / 'results/.cache/lmarena__precomputed__n60000__k2.cascade_trace.json'
OUT = ROOT / 'results/cascade_cache_intervention.json'
N, TL, TH = 60000, 0.80, 0.97
SEEDS = [0, 1, 2]
E2_M = 20000
E3_START = 30000
E3_MS = [1000, 3000, 6000, 12000, None]  # None = all earlier requests
BLOCK = 1000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load():
    emb = np.empty((N, 1024), dtype=np.float32)
    eq = []
    with open(DATA, encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= N:
                break
            r = json.loads(line)
            emb[i] = r['embedding']
            eq.append(r['equivalence_id'])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    _, eq_codes = np.unique(np.array(eq), return_inverse=True)
    return emb, eq_codes


def top2(sims, mask):
    """Top-2 (index, sim) per row of `sims` restricted to `mask`; -1 / nan where fewer candidates."""
    s = np.where(mask, sims, -np.inf)
    idx = np.argpartition(-s, 1, axis=1)[:, :2]
    v = np.take_along_axis(s, idx, axis=1)
    order = np.argsort(-v, axis=1)
    idx, v = np.take_along_axis(idx, order, axis=1), np.take_along_axis(v, order, axis=1)
    idx[~np.isfinite(v)] = -1
    v[~np.isfinite(v)] = np.nan
    return idx, v


def main():
    t0 = time.time()
    emb, eq = load()
    log(f'loaded {N} embeddings in {time.time() - t0:.0f}s')
    pos = np.arange(N)
    perms = {s: np.random.default_rng(100 + s).permutation(N) for s in SEEDS}       # perm[k] = record at position k
    rank = {s: np.argsort(perms[s]) for s in SEEDS}                                   # rank[i] = position of record i
    e2_sets = {}
    for s in SEEDS:
        m = np.zeros(N, bool)
        m[np.random.default_rng(200 + s).choice(N, E2_M, replace=False)] = True
        e2_sets[s] = m
    u = {s: np.random.default_rng(300 + s).random(N) for s in SEEDS}

    names = ['E0'] + [f'E1_s{s}' for s in SEEDS] + [f'E2_s{s}' for s in SEEDS] + \
            [f'E3_m{m or "all"}_s{s}' for m in E3_MS for s in SEEDS]
    res = {n: {'idx': np.full((N, 2), -1, np.int32), 'sim': np.full((N, 2), np.nan, np.float32)} for n in names}

    for b0 in range(0, N, BLOCK):
        rows = np.arange(b0, min(N, b0 + BLOCK))
        sims = emb[rows] @ emb.T
        notself = pos[None, :] != rows[:, None]
        earlier = pos[None, :] < rows[:, None]
        jobs = {'E0': earlier}
        for s in SEEDS:
            jobs[f'E1_s{s}'] = rank[s][None, :] < rank[s][rows][:, None]
            jobs[f'E2_s{s}'] = e2_sets[s][None, :] & notself
        for n, mask in jobs.items():
            i2, v2 = top2(sims, mask)
            res[n]['idx'][rows], res[n]['sim'][rows] = i2, v2
        late = rows >= E3_START
        if late.any():
            lr = rows[late]
            for m in E3_MS:
                for s in SEEDS:
                    mask = earlier[late] if m is None else earlier[late] & (u[s][None, :] < (m / lr)[:, None])
                    i2, v2 = top2(sims[late], mask)
                    res[f'E3_m{m or "all"}_s{s}']['idx'][lr], res[f'E3_m{m or "all"}_s{s}']['sim'][lr] = i2, v2
        if (b0 // BLOCK) % 10 == 0:
            log(f'block {b0 // BLOCK + 1}/{N // BLOCK}  elapsed {time.time() - t0:.0f}s')

    # agreement with the published HNSW trace (E0)
    trace = json.loads(TRACE.read_text(encoding='utf-8'))
    agree = [res['E0']['idx'][i, 0] == t[2][0] for i, t in enumerate(trace) if t[2]]
    simdiff = [abs(res['E0']['sim'][i, 0] - t[0][0]) for i, t in enumerate(trace) if t[0]]

    def outcomes(n):
        idx, sim = res[n]['idx'], res[n]['sim']
        c = np.where(idx >= 0, eq[np.maximum(idx, 0)] == eq[:, None], False)
        g1 = (sim[:, 0] >= TL) & (sim[:, 0] < TH)
        g2 = (sim[:, 1] >= TL) & (sim[:, 1] < TH)
        o1 = g1
        o2 = g1 & ~c[:, 0] & g2
        return c, o1, o2

    def position(n):
        if n.startswith('E1'):
            return rank[int(n[-1])]
        return pos

    summary = {'n': N, 'agreement_with_hnsw_rank1': float(np.mean(agree)),
               'median_abs_sim_diff_rank1': float(np.median(simdiff)), 'experiments': {}}
    edges = np.arange(0, N + 1, 6000)
    for n in names:
        c, o1, o2 = outcomes(n)
        p = position(n)
        e = {}
        for name, sel, lab in [('O1', o1, c[:, 0]), ('O2', o2, c[:, 1])]:
            bins = [{'from': int(a), 'n': int((sel & (p >= a) & (p < b)).sum()),
                     'rate': float(lab[sel & (p >= a) & (p < b)].mean()) if (sel & (p >= a) & (p < b)).any() else None}
                    for a, b in zip(edges[:-1], edges[1:])]
            first, last = sel & (p < N // 10), sel & (p >= N // 2)
            e[name] = {'bins_6k': bins, 'n_total': int(sel.sum()),
                       'first10': float(lab[first].mean()) if first.any() else None, 'n_first10': int(first.sum()),
                       'last50': float(lab[last].mean()) if last.any() else None, 'n_last50': int(last.sum())}
            if e[name]['first10'] is not None and e[name]['last50'] is not None:
                e[name]['delta'] = e[name]['last50'] - e[name]['first10']
        summary['experiments'][n] = e
    OUT.write_text(json.dumps(summary, indent=1), encoding='utf-8')
    np.savez_compressed(ROOT / 'results/.cache/cascade_cache_intervention_top2.npz',
                        **{f'{n}__idx': r['idx'] for n, r in res.items()}, **{f'{n}__sim': r['sim'] for n, r in res.items()})
    log(f'done in {time.time() - t0:.0f}s -> {OUT}')


if __name__ == '__main__':
    main()
