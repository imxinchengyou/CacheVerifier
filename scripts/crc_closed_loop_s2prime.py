"""RESEARCH_PROPOSAL 方向 82: Paper B §6.1 S2' -- weighted CRC whose calibration
window is extended backwards, when it holds audits, until the finite-sample
correction w*/(W+w*) is at most alpha/2.

S2 (Paper B §6.1) recalibrates on the latest RECAL_WINDOW labelled points with
w* = max weight = 1/p. At p = 1-2% the correction alone exceeds alpha whenever
an audit is in the window, so S2 falls back to the strictest threshold; windows
without audits run S1's reject-only rule. S2' changes only the window:

    start from the latest RECAL_WINDOW labelled points; if w* > 1, move the
    window start earlier until W >= w* (2/alpha - 1), or to the first point.

Everything else (frozen threshold, warm-up, cadence, coins, w*) is S2's.
The loop below is cs.run_source's S2 branch with that one change; a
regression check runs S2' with the extension disabled on seed 0 and compares
it with the published S2 seed-0 result.

Usage:
    python -u scripts/crc_closed_loop_s2prime.py --dataset quora
    python -u scripts/crc_closed_loop_s2prime.py --dataset lmarena --frozen <thr> --indices 0,1,2
"""
import argparse
import dataclasses
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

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
from cacheverifier.metrics.core import crc_select_threshold_weighted  # noqa: E402

ALPHA, TAU_LOW, TAU_HIGH = cs.ALPHA, cs.TAU_LOW, cs.TAU_HIGH
WARMUP_N, RECAL_EVERY, RECAL_WINDOW, MIN_POOL = cs.WARMUP_N, cs.RECAL_EVERY, cs.RECAL_WINDOW, cs.MIN_POOL
RATES = (0.01, 0.02, 0.05)
SEEDS = (0, 1, 2)


def run_s2prime(name, rate, records, embeddings, scorer, frozen, seed=0, extend=True):
    store = VectorCacheStore(dim=embeddings.shape[1])
    res = cs.SourceResult(name=name, source="S2", rate=rate)
    insert_rng = np.random.default_rng(seed)
    side_rng = np.random.default_rng(seed + 1_000_003)
    threshold = frozen
    since_last_recal = 0
    pool_scores: list[float] = []
    pool_labels: list[int] = []
    pool_weights: list[float] = []
    audit_pos: list[int] = []  # pool indices of audited points
    win_lens: list[int] = []
    win_audits: list[int] = []
    n_extended = 0
    need = (2.0 / ALPHA - 1.0) / rate  # W needed when w* = 1/rate
    t0 = time.time()
    for i, (record, embedding) in enumerate(zip(records, embeddings)):
        res.n_requests += 1
        match = store.query(embedding)
        if match is None or match.similarity < TAU_LOW:
            outcome = "miss"
        elif match.similarity >= TAU_HIGH:
            outcome = "hit"
        else:
            s = scorer.score(record, match.entry)
            correct = match.entry.equivalence_id == record.equivalence_id
            approved = s > threshold
            audited = approved and side_rng.random() < rate
            res.observations.append(cs.PolicyObs(i, s, correct, threshold, approved, audited))
            if audited:
                res.n_audits += 1
            outcome = "hit" if approved and not audited else "miss"
            label = 1 if correct else 0
            if not approved:
                pool_scores.append(s), pool_labels.append(label), pool_weights.append(1.0)
            elif audited:
                audit_pos.append(len(pool_scores))
                pool_scores.append(s), pool_labels.append(label), pool_weights.append(1.0 / rate)

            since_last_recal += 1
            n_obs = len(res.observations)
            if n_obs >= WARMUP_N and len(pool_scores) >= MIN_POOL and since_last_recal >= RECAL_EVERY:
                n = len(pool_scores)
                start = max(0, n - RECAL_WINDOW)
                has_audit = bool(audit_pos) and audit_pos[-1] >= start
                if extend and has_audit:
                    wt_all = np.asarray(pool_weights)
                    # suffix sums: W(start) = sum of weights[start:]
                    suffix = np.cumsum(wt_all[::-1])[::-1]
                    if suffix[start] < need:
                        ok = np.nonzero(suffix >= need)[0]
                        start = int(ok[-1]) if len(ok) else 0
                        n_extended += 1
                sl = slice(start, None)
                sc, lb, wt = np.array(pool_scores[sl]), np.array(pool_labels[sl]), np.array(pool_weights[sl])
                win_lens.append(n - start)
                win_audits.append(int(np.sum(wt > 1.0)))
                picked = crc_select_threshold_weighted(sc, lb, wt, ALPHA)
                if picked is not None:
                    if picked >= sc.max():
                        res.n_fallback_recalibrations += 1
                    threshold = picked
                    res.n_recalibrations += 1
                    res.thresholds.append(threshold)
                since_last_recal = 0

        if outcome == "hit":
            res.n_served_hits += 1
        should_insert = outcome == "miss" or insert_rng.random() < 0.0  # same rng use as cs.run_source
        if should_insert:
            store.insert(
                CacheEntry(query_id=record.query_id, query=record.query, answer=record.answer,
                           equivalence_id=record.equivalence_id),
                embedding,
            )
        if (i + 1) % 20000 == 0:
            print(f"  [{name}] {i + 1}/{len(records)} gray={len(res.observations)} pool={len(pool_scores)} "
                  f"thr={threshold:.3f} calls={scorer.calls} {time.time() - t0:.0f}s", flush=True)
    res.pool_size_final = len(pool_scores)
    extra = {
        "extend": extend,
        "n_extended_recalibrations": n_extended,
        "window_len_median": float(np.median(win_lens)) if win_lens else None,
        "window_len_max": int(max(win_lens)) if win_lens else None,
        "window_audits_median": float(np.median(win_audits)) if win_audits else None,
        "share_windows_without_audit": float(np.mean(np.array(win_audits) == 0)) if win_audits else None,
    }
    return res, extra


def all_jobs():
    return [(rate, seed) for rate in RATES for seed in SEEDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="quora", choices=["quora", "lmarena", "search_queries_corrected"])
    ap.add_argument("--frozen", type=float, default=None, help="use this frozen threshold instead of re-deriving it")
    ap.add_argument("--indices", default=None, help="comma-separated job indices into all_jobs()")
    ap.add_argument("--no-regression", action="store_true")
    args = ap.parse_args()
    cfg = load_dataset_config(f"configs/{args.dataset}.yaml")
    records = load_jsonl(cfg.processed_path)
    if cfg.max_samples:
        records = records[: cfg.max_samples]
    embeddings = build_embedder(cfg.embedder, cfg.embedder_model).embed(records)
    records = [dataclasses.replace(r, embedding=None) for r in records]
    gc.collect()
    torch.set_num_threads(1)  # scoring on 1 thread reproduced the published §6 S2 trajectories exactly (方向 68 CPU rerun)
    scorer = cs.ScoreCache(base.CrossEncoderVerifier())

    pub = json.loads(Path(f"results/crc_closed_loop_calibration_sources_{args.dataset}.json").read_text())
    if args.frozen is None:
        r1 = base.run_regime("baseline", records, embeddings, cs.scorer_as_verifier(scorer), 1.0, "frozen_after_warmup")
        frozen = r1.post_warmup_threshold
    else:
        frozen = args.frozen
    check = {"frozen": frozen, "frozen_published": pub["frozen_threshold"],
             "frozen_abs_diff": abs(frozen - pub["frozen_threshold"])}
    assert check["frozen_abs_diff"] < 1e-3, "frozen threshold differs from §6 run"

    jobs = all_jobs()
    tag = ""
    if args.indices:
        idx = [int(x) for x in args.indices.split(",")]
        jobs = [all_jobs()[k] for k in idx]
        tag = "_j" + "-".join(map(str, idx))
    path = Path(f"results/crc_closed_loop_s2prime_{args.dataset}{tag}.json")
    out = {"dataset": args.dataset, "alpha": ALPHA, "recal_window": RECAL_WINDOW,
           "device": "cuda" if torch.cuda.is_available() else "cpu", "regression": check, "runs": {}}

    if not args.no_regression and (0.01, 0) in jobs:
        r, _ = run_s2prime("S2-regression@0.01#s0", 0.01, records, embeddings, scorer, frozen, seed=0, extend=False)
        sm = cs.summarize(r)
        pr = pub["runs"]["S2@0.01"]["policy_risk"]
        check["S2@0.01_seed0_policy_risk"] = sm["policy_risk"]
        check["S2@0.01_seed0_published"] = pr
        check["S2@0.01_seed0_fallbacks"] = [r.n_fallback_recalibrations, pub["runs"]["S2@0.01"]["n_fallback_recalibrations"]]
        print(f"regression S2@0.01 s0: risk {sm['policy_risk']:.5f} vs published {pr:.5f}; "
              f"fallbacks {r.n_fallback_recalibrations} vs {pub['runs']['S2@0.01']['n_fallback_recalibrations']}", flush=True)
        assert abs(sm["policy_risk"] - pr) < 1e-3, "S2 seed-0 does not reproduce §6"
        path.write_text(json.dumps(out, indent=1))

    for rate, seed in jobs:
        name = f"S2p@{rate}#s{seed}"
        r, extra = run_s2prime(name, rate, records, embeddings, scorer, frozen, seed=seed, extend=True)
        sm = cs.summarize(r)
        sm.pop("chunks", None)
        sm.update(extra)
        sm["threshold_median"] = float(np.median(r.thresholds)) if r.thresholds else None
        out["runs"][name] = sm
        out["scorer_calls"] = scorer.calls
        print(f"{name}: risk={sm['policy_risk']:.4f} served={sm['served_risk']:.4f} reuse={sm['reuse_rate_gray']:.4f} "
              f"fallback={r.n_fallback_recalibrations}/{r.n_recalibrations} extended={extra['n_extended_recalibrations']} "
              f"win_med={extra['window_len_median']} audits={r.n_audits}", flush=True)
        path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
