"""RESEARCH_PROPOSAL 79.3/79.3a decision analysis on results/redteam_matched_eval*.json (primary set = 'axis').
Triple-level paired bootstrap (B=2000): resample triple ids; positives and negatives of a sampled triple enter
with its multiplicity. Q1: AUC >= 0.70 and AUC - B* >= 0.10 with 99% CI lower bound of (AUC - B*_baseline) > 0,
where the paired baseline is the strongest of {edit size, similarity, B3} on the main set.
Q2: diff arm - text-only arm, per regime, cells (lmarena, quora) x (ranker, nli). Q3: nli - ranker per regime,
cells (lmarena, quora) x (text, diff).
Usage: python scripts/redteam_matched_analyze.py"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import redteam_matched_eval as M  # noqa: E402

B = 2000
KIND = "axis"


def wauc(ps, pw, ns, nw):
    """Weighted P(pos > neg) + 0.5 ties."""
    allv = np.r_[ps, ns]; w = np.r_[pw, -nw]
    order = np.argsort(allv, kind="mergesort"); v = allv[order]; ww = w[order]
    # cumulative negative weight strictly below each value, handling ties
    uniq, start = np.unique(v, return_index=True); end = np.r_[start[1:], len(v)]
    num = 0.0; neg_below = 0.0
    for s, e in zip(start, end):
        seg = ww[s:e]; pw_seg = seg[seg > 0].sum(); nw_seg = -seg[seg < 0].sum()
        num += pw_seg * (neg_below + 0.5 * nw_seg); neg_below += nw_seg
    return num / (pw.sum() * nw.sum())


def main():
    R = json.load(open(ROOT / "results/redteam_matched_eval.json"))["models"]
    ex = ROOT / "results/redteam_matched_eval_extra.json"
    if ex.exists():
        R.update(json.load(open(ex))["models"])
    G = json.load(open(M.GATES))[KIND]
    T = M.triples()
    any_m = next(iter(R.values()))[KIND]
    pi, ni = np.array(any_m["pos_i"]), np.array(any_m["neg_i"])
    # baselines on the main set (higher = accept)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    pos_items = [tuple(p) for p in G["main_pos"]]
    assert [i for i, _ in pos_items] == pi.tolist()
    cur_p = [e for _, e in pos_items]; cur_n = [T[i]["query_a"] for i in ni]
    cq_p = [T[i]["query_b"] for i in pi]; cq_n = [T[i]["query_b"] for i in ni]
    sim = lambda a, b: np.sum(enc.encode(a, normalize_embeddings=True) * enc.encode(b, normalize_embeddings=True), 1)
    base = {"editsize": (-np.array([M.ndiff(c, q) for c, q in zip(cq_p, cur_p)], float),
                         -np.array([M.ndiff(c, q) for c, q in zip(cq_n, cur_n)], float)),
            "sim": (sim(cur_p, cq_p), sim(cur_n, cq_n)),
            "b3": (-np.array([M.b3_flag(c, q) for c, q in zip(cq_p, cur_p)], float),
                   -np.array([M.b3_flag(c, q) for c, q in zip(cq_n, cur_n)], float))}
    ones_p, ones_n = np.ones(len(pi)), np.ones(len(ni))
    for k, (p, n) in list(base.items()):  # orient each baseline to its better direction (as in the gates)
        if wauc(p, ones_p, n, ones_n) < 0.5:
            base[k] = (-p, -n)
    scores = {m: (np.array(r[KIND]["pos_scores"]), np.array(r[KIND]["neg_scores"])) for m, r in R.items()}
    scores.update({"BASE_" + k: v for k, v in base.items()})
    point = {m: wauc(p, ones_p, n, ones_n) for m, (p, n) in scores.items()}
    bstar = max(("BASE_" + k for k in base), key=lambda k: point[k])

    ids = np.arange(len(T)); rng = np.random.default_rng(0)
    boot = {m: np.empty(B) for m in scores}
    for b in range(B):
        cnt = np.bincount(rng.choice(ids, len(ids)), minlength=len(T)).astype(float)
        wp, wn = cnt[pi], cnt[ni]
        for m, (p, n) in scores.items():
            boot[m][b] = wauc(p, wp, n, wn)

    def diff(a, b_, lvl=0.95):
        d = boot[a] - boot[b_]; lo, hi = np.quantile(d, [(1 - lvl) / 2, 1 - (1 - lvl) / 2])
        return {"diff": point[a] - point[b_], "lo": float(lo), "hi": float(hi)}

    out = {"bstar": bstar, "bstar_auc": point[bstar], "auc": point,
           "auc_ci95": {m: [float(x) for x in np.quantile(boot[m], [0.025, 0.975])] for m in scores}}
    # Q1
    q1 = {}
    for m in R:
        d = diff(m, bstar, 0.99)
        q1[m] = {**d, "auc": point[m], "pass": point[m] >= 0.70 and d["diff"] >= 0.10 and d["lo"] > 0}
    out["Q1"] = q1
    # Q2 / Q3 cells
    name = lambda ds, base_, arm, reg: f"{ds}_{base_}_{arm}" + ("_parapos" if reg == "parapos" else "")
    q2, q3 = {}, {}
    for reg in ("orig", "parapos"):
        q2[reg] = {f"{ds}_{b_}": diff(name(ds, b_, "diff_adv", reg), name(ds, b_, "adv", reg))
                   for ds in ("lmarena", "quora") for b_ in ("ranker", "nli")}
        q3[reg] = {f"{ds}_{arm}": diff(name(ds, "nli", arm, reg), name(ds, "ranker", arm, reg))
                   for ds in ("lmarena", "quora") for arm in ("adv", "diff_adv")}

    def verdict(cells_by_reg, pos_label, null_label):
        yes = [reg for reg, c in cells_by_reg.items()
               if sum(v["diff"] >= 0.05 and v["lo"] > 0 for v in c.values()) >= 3]
        if yes:
            return f"{pos_label} ({','.join(yes)})"
        if all(v["diff"] < 0.02 for c in cells_by_reg.values() for v in c.values()):
            return null_label
        return "INCONCLUSIVE"
    out["Q2"], out["Q3"] = q2, q3
    out["Q2_verdict"] = verdict(q2, "DIFF HELPS", "DIFF NO HELP")
    out["Q3_verdict"] = verdict(q3, "NLI BETTER", "NO DIFFERENCE")
    out["Q1_verdict"] = [m for m, v in q1.items() if v["pass"]] or "NONE"
    (ROOT / "results/redteam_matched_decision.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("B* =", bstar, round(point[bstar], 3))
    for m in R:
        v = q1[m]; r = R[m][KIND]
        print(f"{m:34s} AUC={point[m]:.3f}  vs B*: {v['diff']:+.3f} [99%: {v['lo']:+.3f},{v['hi']:+.3f}]"
              f"{'  PASS' if v['pass'] else ''}   FR={r['fr_pct']:.1f} FA={r['fa_pct']:.1f} FA@FR10={r['fa_at_fr10']:.1f}")
    for q, d in (("Q2", q2), ("Q3", q3)):
        for reg, c in d.items():
            print(q, reg, {k: f"{v['diff']:+.3f}[{v['lo']:+.3f},{v['hi']:+.3f}]" for k, v in c.items()})
    print("Q1:", out["Q1_verdict"], "| Q2:", out["Q2_verdict"], "| Q3:", out["Q3_verdict"])


if __name__ == "__main__":
    main()
