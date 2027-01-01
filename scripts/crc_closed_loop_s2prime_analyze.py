"""RESEARCH_PROPOSAL 方向 82: apply the preregistered verdict for S2' vs S2.

Reads results/crc_closed_loop_s2prime_<ds>*.json (S2') and the 3-seed S2 runs
stored with 方向 68 (results/crc_closed_loop_audited_aci_<ds>.json), writes
results/crc_closed_loop_s2prime_summary.json.

Verdict (fixed before the runs):
  validity  every cell's 3-seed mean gate risk <= 1.1 alpha (2.2%)
  relative  >= 4 of the 6 cells at p in {1%, 2%}: S2' gray reuse >= 1.25 x S2
  absolute  >= 2 streams with (S2' - S2 gray reuse) x gray share of requests
            >= 0.5 pp of all requests at p = 1% or 2%
"""
import glob
import json
from pathlib import Path

import numpy as np

DS = ["quora", "search_queries_corrected", "lmarena"]
RATES = [0.01, 0.02, 0.05]
SEEDS = [0, 1, 2]
ALPHA = 0.02


def load_runs(pattern):
    runs = {}
    for f in sorted(glob.glob(pattern)):
        runs.update(json.loads(Path(f).read_text())["runs"])
    return runs


def main():
    out = {"cells": {}, "verdict": {}}
    valid_all, rel_hits, abs_streams = True, 0, set()
    for ds in DS:
        s2p = load_runs(f"results/crc_closed_loop_s2prime_{ds}*.json")
        s2 = json.loads(Path(f"results/crc_closed_loop_audited_aci_{ds}.json").read_text())["runs"]
        for p in RATES:
            a = [s2p.get(f"S2p@{p}#s{s}") for s in SEEDS]
            b = [s2[f"S2@{p}#s{s}"] for s in SEEDS]
            if any(x is None for x in a):
                print(f"{ds} p={p}: missing S2' runs")
                valid_all = None if valid_all is not False else False
                continue
            risk = float(np.mean([x["policy_risk"] for x in a]))
            reuse = float(np.mean([x["reuse_rate_gray"] for x in a]))
            reuse_s2 = float(np.mean([x["reuse_rate_gray"] for x in b]))
            risk_s2 = float(np.mean([x["policy_risk"] for x in b]))
            gray_share = float(np.mean([x["n_gray_zone_policy"] / x["n_requests"] if "n_requests" in x
                                        else x["n_gray_zone_policy"] / {"quora": 60000, "lmarena": 60000,
                                                                          "search_queries_corrected": 150000}[ds]
                                        for x in a]))
            abs_gain_pp = 100 * (reuse - reuse_s2) * gray_share
            ratio = reuse / reuse_s2 if reuse_s2 > 0 else float("inf")
            cell = {
                "s2p_risk": risk, "s2p_risk_by_seed": [x["policy_risk"] for x in a],
                "s2_risk": risk_s2, "s2p_reuse_gray": reuse, "s2_reuse_gray": reuse_s2,
                "reuse_ratio": ratio, "abs_gain_pp_all_requests": abs_gain_pp, "gray_share": gray_share,
                "s2p_fallbacks": [f"{x['n_fallback_recalibrations']}/{x['n_recalibrations']}" for x in a],
                "s2p_window_median": [x.get("window_len_median") for x in a],
                "s2p_extra_llm_call_share": float(np.mean([x["extra_llm_call_share"] for x in a])),
            }
            out["cells"][f"{ds}@{p}"] = cell
            if risk > 1.1 * ALPHA:
                valid_all = False
            if p in (0.01, 0.02):
                rel_hits += ratio >= 1.25
                if abs_gain_pp >= 0.5:
                    abs_streams.add(ds)
            print(f"{ds:26s} p={p:.2f}  S2' risk {100*risk:.2f}% {['%.2f' % (100*x['policy_risk']) for x in a]}  "
                  f"S2 risk {100*risk_s2:.2f}%  reuse S2' {100*reuse:.1f}% vs S2 {100*reuse_s2:.1f}% "
                  f"(x{ratio:.2f}, {abs_gain_pp:+.2f}pp of requests)  fallbacks {cell['s2p_fallbacks']}")
    verdict = {
        "validity_all_cells_le_2.2pct": valid_all,
        "relative_cells_ge_1.25x_of_6": int(rel_hits),
        "absolute_streams_ge_0.5pp": sorted(abs_streams),
    }
    if valid_all is False:
        verdict["decision"] = "CLOSE"
    elif valid_all is None:
        verdict["decision"] = "INCOMPLETE"
    elif rel_hits >= 4 and len(abs_streams) >= 2:
        verdict["decision"] = "CONTINUE"
    else:
        verdict["decision"] = "INCONCLUSIVE"
    out["verdict"] = verdict
    print(json.dumps(verdict, indent=1))
    Path("results/crc_closed_loop_s2prime_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
