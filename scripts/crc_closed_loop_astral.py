"""RESEARCH_PROPOSAL 方向 70: Paper B §6 S6 arm -- AstralCache's budget-gated admission (Wang, Yang & Ma,
arXiv:2612.26411, Eqs. 8-9, Thm 4.3) inside the §6 write-on-miss closed loop. Compared with S2/S4 from 方向 68
(same streams, alpha, warm-up, frozen threshold, audit-coin construction).

S6 (preregistered): after warm-up, with t = post-warm-up gray-zone rounds,
  G_t = 1{raw > frozen};  I_t = G_t * 1{B_{t-1} + 1 <= delta t};  audit A_t ~ Bern(eps) if admitted;
  R_t = I_t (1 - A_t);  J_t += I_t A_t E_t;  B_t = min(B_{t-1} + R_t, (b J_t + log(1/a_ctl)) / a),
  a = -log(1-eps)/2, b = log(1 + sqrt(1-eps)), a_ctl = 0.05.
Sensitivity (seed 0): (a) t counts every post-warm-up request; (b) budget only, G_t = 1.

Usage:
    python -u scripts/crc_closed_loop_astral.py --selftest
    python -u scripts/crc_closed_loop_astral.py --dataset quora [--indices 0,1,...]
"""
import argparse
import dataclasses
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ALPHA = 0.02
WARMUP_N = 1500
RATES = (0.01, 0.02, 0.05)
SEEDS = (0, 1, 2)
ALPHA_CTL = 0.05


class BudgetLedger:
    """AstralCache Eqs. 8-9: admission gate and upper certificate B_t on served errors F_t."""

    def __init__(self, eps, delta=ALPHA, alpha_ctl=ALPHA_CTL):
        self.delta = delta
        self.a = -0.5 * math.log(1 - eps)
        self.b = math.log(1 + math.sqrt(1 - eps))
        self.c0 = math.log(1 / alpha_ctl)
        self.B = 0.0
        self.J = 0
        self.t = 0
        self.F = 0  # true served errors (simulation only, never used by the gate)
        self.violated = False

    def tick(self):
        self.t += 1

    def admits(self, proposal):
        return bool(proposal) and self.B + 1 <= self.delta * self.t

    def update(self, admitted, audited, wrong):
        R = int(admitted and not audited)
        self.J += int(admitted and audited and wrong)
        self.F += int(R and wrong)
        self.B = min(self.B + R, (self.b * self.J + self.c0) / self.a)
        if self.F > self.B + 1e-9:
            self.violated = True


def selftest():
    """Correctness check on iid streams (not a result): P(exists t: F_t > B_t) <= alpha_ctl and F_t <= delta t."""
    rng = np.random.default_rng(0)
    for eps in RATES:
        for err in (0.02, 0.1, 0.3):
            viol = over = 0
            reuse = []
            n = 400
            for _ in range(n):
                L = BudgetLedger(eps)
                served = 0
                for _t in range(20_000):
                    L.tick()
                    adm = L.admits(True)
                    aud = adm and rng.random() < eps
                    w = rng.random() < err
                    L.update(adm, aud, w)
                    served += adm and not aud
                    if L.F > ALPHA * L.t + 1e-9:
                        over += 1
                        break
                viol += L.violated
                reuse.append(served / 20_000)
            print(f"eps={eps} err={err}: runs with F_t>B_t {viol}/{n} (<= {ALPHA_CTL * n:.0f} expected), "
                  f"runs with F_t>delta*t {over}/{n}, mean reuse {np.mean(reuse):.4f}")


def run_astral(name, rate, records, embeddings, scorer, frozen, seed=0, count_all=False, budget_only=False):
    import crc_closed_loop_calibration_sources as cs
    from cacheverifier.cache.store import CacheEntry, VectorCacheStore
    store = VectorCacheStore(dim=embeddings.shape[1])
    res = cs.SourceResult(name=name, source="S6", rate=rate)
    side_rng = np.random.default_rng(seed + 1_000_003)  # same coin stream construction as S2/S4
    n_warm = 0
    ledger = None
    n_proposed = n_blocked = 0
    first_admit = None
    t0 = time.time()
    for i, (record, embedding) in enumerate(zip(records, embeddings)):
        res.n_requests += 1
        if ledger is not None and count_all:
            ledger.tick()
        match = store.query(embedding)
        if match is None or match.similarity < cs.TAU_LOW:
            outcome = "miss"
        elif match.similarity >= cs.TAU_HIGH:
            outcome = "hit"
        else:
            raw = scorer.score(record, match.entry)
            correct = match.entry.equivalence_id == record.equivalence_id
            if ledger is None:
                approved = raw > frozen
            else:
                if not count_all:
                    ledger.tick()
                proposal = True if budget_only else raw > frozen
                approved = ledger.admits(proposal)
                n_proposed += bool(proposal)
                n_blocked += bool(proposal) and not approved
                if approved and first_admit is None:
                    first_admit = ledger.t
            audited = approved and side_rng.random() < rate
            res.observations.append(cs.PolicyObs(i, raw, correct, frozen, approved, audited))
            if audited:
                res.n_audits += 1
            outcome = "hit" if approved and not audited else "miss"
            if ledger is None:
                n_warm += 1
                if n_warm == WARMUP_N:
                    ledger = BudgetLedger(rate)
            else:
                ledger.update(approved, audited, not correct)
                res.thresholds.append(frozen)
        if outcome == "hit":
            res.n_served_hits += 1
        if outcome == "miss":
            store.insert(CacheEntry(query_id=record.query_id, query=record.query, answer=record.answer,
                                    equivalence_id=record.equivalence_id), embedding)
        if (i + 1) % 20000 == 0:
            print(f"  [{name}] {i + 1}/{len(records)} gray={len(res.observations)} "
                  f"B={ledger.B if ledger else None} {time.time() - t0:.0f}s", flush=True)
    post = res.observations[WARMUP_N:]
    T = len(post)
    extra = {"seed": seed, "count_all_requests": count_all, "budget_only": budget_only, "alpha_ctl": ALPHA_CTL,
             "T_gray": T, "t_ledger": ledger.t, "F_T": ledger.F, "B_T": ledger.B, "J_T": ledger.J,
             "delta_t": ALPHA * ledger.t, "theorem_event_failed": ledger.violated,
             "share_proposals_blocked_by_budget": n_blocked / max(n_proposed, 1),
             "first_admission_round": first_admit,
             "risk_second_half": float(np.mean([o.approved and not o.correct for o in post[T // 2:]]))}
    return res, extra


def all_jobs():
    jobs = [(rate, seed, False, False) for rate in RATES for seed in SEEDS]
    jobs += [(rate, 0, True, False) for rate in RATES]
    jobs += [(rate, 0, False, True) for rate in RATES]
    return jobs


def job_name(rate, seed, count_all, budget_only):
    return f"S6@{rate}" + ("|all_requests" if count_all else "") + ("|budget_only" if budget_only else "") + f"#s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dataset", default="quora", choices=["quora", "lmarena", "search_queries_corrected"])
    ap.add_argument("--indices", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return

    import torch
    torch.backends.mps.is_available = lambda: False  # per-pair scoring on MPS is ~0.7 s/call
    torch.set_num_threads(1 if args.indices else 4)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import crc_closed_loop_calibration_sources as cs
    import crc_closed_loop_self_selection as base
    from cacheverifier.config import load_dataset_config
    from cacheverifier.data.loaders import load_jsonl
    from cacheverifier.experiments.run_baselines import build_embedder
    assert cs.ALPHA == ALPHA and cs.WARMUP_N == WARMUP_N

    cfg = load_dataset_config(f"configs/{args.dataset}.yaml")
    records = load_jsonl(cfg.processed_path)
    if cfg.max_samples:
        records = records[: cfg.max_samples]
    embeddings = build_embedder(cfg.embedder, cfg.embedder_model).embed(records)
    records = [dataclasses.replace(r, embedding=None) for r in records]
    gc.collect()
    scorer = cs.ScoreCache(base.CrossEncoderVerifier())
    frozen = json.loads(Path(f"results/crc_closed_loop_calibration_sources_{args.dataset}.json").read_text())["frozen_threshold"]

    jobs = all_jobs()
    tag = ""
    if args.indices:
        idx = [int(x) for x in args.indices.split(",")]
        jobs = [jobs[k] for k in idx]
        tag = "_j" + "-".join(map(str, idx))
    path = Path(f"results/crc_closed_loop_astral_{args.dataset}{tag}.json")
    out = {"dataset": args.dataset, "alpha": ALPHA, "frozen_threshold": frozen, "alpha_ctl": ALPHA_CTL,
           "device": "cuda" if torch.cuda.is_available() else "cpu", "runs": {}}
    for rate, seed, count_all, budget_only in jobs:
        name = job_name(rate, seed, count_all, budget_only)
        r, extra = run_astral(name, rate, records, embeddings, scorer, frozen, seed=seed,
                              count_all=count_all, budget_only=budget_only)
        sm = cs.summarize(r); sm.pop("chunks", None); sm.update(extra)
        print(f"{name}: risk={sm['policy_risk']:.4f} served={sm['served_risk']:.4f} reuse={sm['reuse_rate_gray']:.4f} "
              f"hit={sm['hit_rate_all_requests']:.4f} F={extra['F_T']} B={extra['B_T']:.1f} dT={extra['delta_t']:.1f} "
              f"fail={extra['theorem_event_failed']} blocked={extra['share_proposals_blocked_by_budget']:.2f}", flush=True)
        out["runs"][name] = sm
        path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
