"""RESEARCH_PROPOSAL 方向 68 (Paper B formal §4.5, "[Added 2026-12-17]"): S4 arm -- Theorem 1's audited ACI inside the
§4.4 write-on-miss closed loop, compared with S2 (reject labels + random audit +
1/p-weighted CRC) on the same streams, alpha, warm-up and frozen threshold.

S4 (preregistered):
  * warm-up (first WARMUP_N gray-zone observations): frozen threshold, as S2;
    audit coins are drawn from the first request on, as S2.
  * score normalization: empirical CDF F of the warm-up gray-zone scores,
    fixed afterwards; s = F(raw score) in [0, 1].
  * after warm-up: theta_1 = F(frozen), theta_lo = 0, A_t = 1{s_t >= theta_t},
    audit with prob p if approved, e_hat = A*Z*w/p (f = 0),
    theta_{t+1} = max(theta_lo, theta_t + gamma*(e_hat - alpha)).
  * Theorem 1 bound (delta = 0.1, p_min = p, T_max = T) checked per run.

Usage:
    python -u scripts/crc_closed_loop_audited_aci.py --dataset quora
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
import torch

# Per-pair scoring on Apple MPS costs ~0.7 s/call with several processes; CPU is ~8 ms/call.
torch.backends.mps.is_available = lambda: False
torch.set_num_threads(4)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crc_closed_loop_calibration_sources as cs  # noqa: E402
import crc_closed_loop_self_selection as base  # noqa: E402
from cacheverifier.cache.store import CacheEntry, VectorCacheStore  # noqa: E402
from cacheverifier.config import load_dataset_config  # noqa: E402
from cacheverifier.data.loaders import load_jsonl  # noqa: E402
from cacheverifier.experiments.run_baselines import build_embedder  # noqa: E402

ALPHA, TAU_LOW, TAU_HIGH, WARMUP_N = cs.ALPHA, cs.TAU_LOW, cs.TAU_HIGH, cs.WARMUP_N
RATES = (0.01, 0.02, 0.05)
GAMMA_MAIN, GAMMA_SENS = 0.01, (0.003, 0.03)
SEEDS = (0, 1, 2)
DELTA, THETA_LO = 0.1, 0.0


def theorem1_bound(T, V, p, gamma, theta1, alpha=ALPHA, delta=DELTA):
    K = math.ceil(math.log2(T / p))
    L = math.log((K + 1) / delta)
    return alpha + (1 - theta1 + gamma / p) / (gamma * T) + (2 * math.sqrt(max(V, 1.0) * L) + 2 * L / (3 * p)) / T


def run_aci(name, rate, gamma, records, embeddings, scorer, frozen, seed=0) -> tuple[cs.SourceResult, dict]:
    store = VectorCacheStore(dim=embeddings.shape[1])
    res = cs.SourceResult(name=name, source="S4", rate=rate)
    side_rng = np.random.default_rng(seed + 1_000_003)  # same coin stream construction as S2
    threshold_raw = frozen
    warm_scores: list[float] = []
    F = None  # sorted warm-up scores once fixed
    theta = theta1 = None
    V = 0.0
    n_theta_above_1 = 0
    t0 = time.time()
    for i, (record, embedding) in enumerate(zip(records, embeddings)):
        res.n_requests += 1
        match = store.query(embedding)
        if match is None or match.similarity < TAU_LOW:
            outcome = "miss"
        elif match.similarity >= TAU_HIGH:
            outcome = "hit"
        else:
            raw = scorer.score(record, match.entry)
            correct = match.entry.equivalence_id == record.equivalence_id
            w = 0 if correct else 1
            if F is None:  # warm-up: frozen threshold, exactly as S2
                approved = raw > threshold_raw
                thr_used = threshold_raw
                warm_scores.append(raw)
            else:
                s = np.searchsorted(F, raw, side="right") / len(F)
                approved = s >= theta
                thr_used = theta
            audited = approved and side_rng.random() < rate
            res.observations.append(cs.PolicyObs(i, raw, correct, thr_used, approved, audited))
            if audited:
                res.n_audits += 1
            outcome = "hit" if approved and not audited else "miss"
            if F is None:
                if len(warm_scores) == WARMUP_N:
                    F = np.sort(np.array(warm_scores))
                    theta = theta1 = float(np.searchsorted(F, frozen, side="right") / len(F))
            else:
                e_hat = (w / rate) if audited else 0.0
                if approved:
                    V += w * (1 - rate) / rate
                theta = max(THETA_LO, theta + gamma * (e_hat - ALPHA))
                n_theta_above_1 += theta > 1
                res.thresholds.append(theta)
        if outcome == "hit":
            res.n_served_hits += 1
        if outcome == "miss":
            store.insert(CacheEntry(query_id=record.query_id, query=record.query, answer=record.answer,
                                    equivalence_id=record.equivalence_id), embedding)
        if (i + 1) % 20000 == 0:
            print(f"  [{name}] {i + 1}/{len(records)} gray={len(res.observations)} theta={theta} {time.time() - t0:.0f}s", flush=True)
    post = res.observations[WARMUP_N:]
    T = len(post)
    realized = float(np.mean([o.approved and not o.correct for o in post]))
    bound = theorem1_bound(T, V, rate, gamma, theta1)
    extra = {"gamma": gamma, "seed": seed, "theta1": theta1, "T": T, "V_T": V, "bound": bound,
             "realized_avg_e": realized, "bound_violated": realized > bound,
             "share_rounds_theta_above_1": n_theta_above_1 / max(T, 1),
             "risk_second_half": float(np.mean([o.approved and not o.correct for o in post[T // 2:]]))}
    return res, extra


def all_jobs():
    jobs = [("S2", rate, None, seed) for rate in RATES for seed in SEEDS]
    jobs += [("S4", rate, GAMMA_MAIN, seed) for rate in RATES for seed in SEEDS]
    jobs += [("S4", rate, g, 0) for rate in RATES for g in GAMMA_SENS]
    return jobs


def job_name(src, rate, gamma, seed):
    return f"S2@{rate}#s{seed}" if src == "S2" else f"S4@{rate}|g{gamma}#s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="quora", choices=["quora", "lmarena", "search_queries_corrected"])
    ap.add_argument("--frozen", type=float, default=None,
                    help="skip the regime-1 baseline and use this frozen threshold (worker mode)")
    ap.add_argument("--worker", default=None, help="i/n: run every n-th job starting at i (worker mode)")
    ap.add_argument("--indices", default=None, help="comma-separated job indices into all_jobs() (worker mode)")
    args = ap.parse_args()
    cfg = load_dataset_config(f"configs/{args.dataset}.yaml")
    records = load_jsonl(cfg.processed_path)
    if cfg.max_samples:
        records = records[: cfg.max_samples]
    embeddings = build_embedder(cfg.embedder, cfg.embedder_model).embed(records)
    records = [dataclasses.replace(r, embedding=None) for r in records]  # drop the per-record float tuples
    gc.collect()
    if args.worker or args.indices:
        torch.set_num_threads(1)
    scorer = cs.ScoreCache(base.CrossEncoderVerifier())

    pub = json.loads(Path(f"results/crc_closed_loop_calibration_sources_{args.dataset}.json").read_text())
    if args.frozen is None:
        r1 = base.run_regime("baseline", records, embeddings, cs.scorer_as_verifier(scorer), 1.0, "frozen_after_warmup")
        frozen = r1.post_warmup_threshold
    else:
        frozen = args.frozen
    print(f"frozen {frozen} published {pub['frozen_threshold']}", flush=True)
    out_check = {"frozen_abs_diff": abs(frozen - pub["frozen_threshold"]), "frozen_given": args.frozen is not None}
    # §6 ran on a CUDA GPU; CPU floats differ in the last digits, so allow a small tolerance and record it.
    assert out_check["frozen_abs_diff"] < 1e-3, "frozen threshold differs from §6 run"

    jobs = all_jobs()
    tag = ""
    if args.worker:
        i, n = map(int, args.worker.split("/"))
        jobs = jobs[i::n]
        tag = f"_w{i}of{n}"
    if args.indices:
        idx = [int(x) for x in args.indices.split(",")]
        jobs = [all_jobs()[k] for k in idx]
        tag = "_j" + "-".join(map(str, idx))
    path = Path(f"results/crc_closed_loop_audited_aci_{args.dataset}{tag}.json")
    out = {"dataset": args.dataset, "alpha": ALPHA, "frozen_threshold": frozen,
           "device": "cuda" if torch.cuda.is_available() else "cpu", "regression": out_check, "runs": {}}
    for src, rate, gamma, seed in jobs:
        name = job_name(src, rate, gamma, seed)
        if src == "S2":
            r = cs.run_source(name, "S2", rate, records, embeddings, scorer, frozen, seed=seed)
            sm = cs.summarize(r); sm.pop("chunks", None)
            if seed == 0:
                pr = pub["runs"][f"S2@{rate}"]["policy_risk"]
                print(f"  S2@{rate} seed0 regression: {sm['policy_risk']:.5f} vs published {pr:.5f}", flush=True)
                out_check[f"S2@{rate}_policy_risk_abs_diff"] = abs(sm["policy_risk"] - pr)
                assert abs(sm["policy_risk"] - pr) < 1e-3, "S2 seed-0 does not reproduce §6"
            print(f"{name}: risk={sm['policy_risk']:.4f} reuse={sm['reuse_rate_gray']:.4f} hit={sm['hit_rate_all_requests']:.4f}", flush=True)
        else:
            r, extra = run_aci(name, rate, gamma, records, embeddings, scorer, frozen, seed=seed)
            sm = cs.summarize(r); sm.pop("chunks", None); sm.update(extra)
            sm["threshold_median"] = float(np.median(r.thresholds)) if r.thresholds else None
            print(f"{name}: risk={sm['policy_risk']:.4f} (2nd half {extra['risk_second_half']:.4f}) bound={extra['bound']:.4f} "
                  f"viol={extra['bound_violated']} reuse={sm['reuse_rate_gray']:.4f} hit={sm['hit_rate_all_requests']:.4f} "
                  f"theta>1 {extra['share_rounds_theta_above_1']:.2f}", flush=True)
        out["runs"][name] = sm
        out["scorer_calls"] = scorer.calls
        path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
