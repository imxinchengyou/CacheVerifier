"""RESEARCH_PROPOSAL 方向 79.3/79.3a: edit-size-matched red-team test.
Positives are minimal meaning-preserving edits of query_b (1-4 changed tokens), so edit size no longer encodes the
label. Two positive sets per triple:
  axis    : edit along the same axis as the triple's adversarial negative, meaning preserved (PRIMARY)
  generic : synonym / function-word edit (SECONDARY)
A positive is kept only if: 1 <= changed tokens <= 4, cos(edit, query_b) >= 0.80, and BOTH deepseek-chat and
gpt-4o-mini say the two questions have the same correct answer. Up to 3 attempts per (triple, set).
Usage:
    python -u scripts/redteam_matched_eval.py gen      (local: needs .env keys)
    python -u scripts/redteam_matched_eval.py gates    (local)
    python -u scripts/redteam_matched_eval.py score    (GPU)
"""
import difflib, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from qcached_redteam_eval import word_diff_summary, detect_decision_threshold, DIFF_TEMPLATE  # noqa: E402
from redteam_false_reject_eval import MODELS, MODELS_PARAPOS, triples  # noqa: E402

D = ROOT / "results" / "redteam_fr"
GEN = D / "matched_positives.jsonl"
GATES = ROOT / "results" / "redteam_matched_gates.json"
OUT = ROOT / "results" / "redteam_matched_eval.json"
TAU_LOW = 0.80
NEG_WORDS = {"not", "no", "never", "cannot", "without", "nor", "none"}
COMMON = ("Change only 1 to 3 words. The edited question must ask exactly the same thing and have exactly the same "
          "correct answer. Output only the edited question.")
AXIS = {
    "negation": "Keep the negation but express it differently (for example don't <-> do not, cannot <-> can not, "
                "NOT <-> not), or change one other word to an exact synonym. The polarity must not change.",
    "quantity_swap": "Write the same number or amount in a different but exactly equal form (for example 12 <-> "
                     "twelve, $1,200 <-> 1200 dollars, 30 days <-> thirty days). The value must not change.",
    "entity_swap": "Refer to the same entity in a different way (alias, abbreviation or full name, for example U.S. "
                   "<-> United States, NYC <-> New York City). It must remain exactly the same entity.",
    "direction": "Reorder or reword the direction phrase so that the direction stays the same (for example 'from X "
                 "to Y' <-> 'to Y from X', 'into' <-> 'onto' only if equivalent). The direction must not change.",
    "action_verb": "Replace the action verb with an exact synonym (for example cancel <-> terminate, buy <-> "
                   "purchase). The action must not change.",
}
GENERIC = ("Swap one word for an exact synonym, or change the question frame (for example 'How do I' <-> 'How can "
           "I'), or add or remove a filler word such as please or exactly. Do not change any entity, number, unit, "
           "negation, direction, action or condition.")
CHK = ("Do QUESTION 1 and QUESTION 2 ask for the same thing, so that one correct answer is correct for both? "
       "Reply with exactly one word: YES or NO.")


def ndiff(cached, cur):
    a, b = cached.split(), cur.split()
    return sum((i2 - i1) + (j2 - j1) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes()
               if t != "equal")


def diff_tokens(cached, cur):
    a, b = cached.split(), cur.split(); out = []
    for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if t != "equal":
            out += [(k, a[k]) for k in range(i1, i2)] + [(k, b[k]) for k in range(j1, j2)]
    return out


def b3_flag(cached, cur):
    """1 = diff contains a digit, a negation word, or a non-initial capitalized token."""
    for pos, w in diff_tokens(cached, cur):
        lw = re.sub(r"[^\w']", "", w.lower())
        if re.search(r"\d", w) or lw in NEG_WORDS or lw.endswith("n't"):
            return 1
        if pos > 0 and w[:1].isupper():
            return 1
    return 0


def cmd_gen():
    import requests
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    keys = {"ds": os.environ["DEEPSEEK_API_KEY"], "oa": os.environ["OPENAI_API_KEY"]}
    URL = {"ds": "https://api.deepseek.com/chat/completions", "oa": "https://api.openai.com/v1/chat/completions"}
    MOD = {"ds": "deepseek-chat", "oa": "gpt-4o-mini"}
    loc = threading.local()

    def chat(who, sys_p, user, mt, temp):
        if not hasattr(loc, "s"):
            loc.s = requests.Session()
        body = {"model": MOD[who], "temperature": temp, "max_tokens": mt,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]}
        for att in range(6):
            try:
                r = loc.s.post(URL[who], headers={"Authorization": f"Bearer {keys[who]}"}, json=body, timeout=120)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2.0 * (att + 1)); continue
                r.raise_for_status()
                return (r.json()["choices"][0]["message"].get("content") or "").strip()
            except Exception:  # noqa: BLE001
                time.sleep(1.5 * (att + 1))
        return None

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    lock = threading.Lock()

    def same(who, q1, q2):
        v = chat(who, CHK, f"QUESTION 1:\n{q1}\n\nQUESTION 2:\n{q2}", 3, 0.0) or ""
        m = re.findall(r"\b(YES|NO)\b", v.upper())
        return m[-1] if m else "?"

    def one(job):
        i, kind, t = job
        instr = (AXIS[t["category"]] if kind == "axis" else GENERIC) + " " + COMMON
        log = []
        for att in range(3):
            e = chat("ds", instr, t["query_b"], 120, 0.7)
            if not e:
                continue
            e = e.strip().strip('"')
            n = ndiff(t["query_b"], e)
            if not 1 <= n <= 4:
                log.append({"edit": e, "fail": f"ndiff={n}"}); continue
            with lock:
                x, y = enc.encode([e, t["query_b"]], normalize_embeddings=True)
            sim = float(x @ y)
            if sim < TAU_LOW:
                log.append({"edit": e, "fail": f"sim={sim:.3f}"}); continue
            v_ds, v_oa = same("ds", t["query_b"], e), same("oa", t["query_b"], e)
            if v_ds == "YES" and v_oa == "YES":
                return {"i": i, "kind": kind, "edit": e, "ndiff": n, "sim": sim, "attempts": att + 1, "log": log}
            log.append({"edit": e, "fail": f"same ds={v_ds} oa={v_oa}"})
        return {"i": i, "kind": kind, "edit": None, "attempts": 3, "log": log}

    T = triples()
    jobs = [(i, k, t) for i, t in enumerate(T) for k in ("axis", "generic")]
    with ThreadPoolExecutor(max_workers=40) as ex:
        rows = list(ex.map(one, jobs))
    D.mkdir(parents=True, exist_ok=True)
    with open(GEN, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for k in ("axis", "generic"):
        rk = [r for r in rows if r["kind"] == k]
        print(k, "kept", sum(r["edit"] is not None for r in rk), "/", len(rk), flush=True)


def auc(pos, neg):
    """P(score_pos > score_neg) + 0.5 ties."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = np.argsort(np.argsort(np.r_[pos, neg], kind="mergesort"), kind="mergesort").astype(float)
    # average ranks for ties
    allv = np.r_[pos, neg]; order = np.argsort(allv, kind="mergesort"); ranks = np.empty(len(allv))
    sv = allv[order]; k = 0
    while k < len(sv):
        j = k
        while j + 1 < len(sv) and sv[j + 1] == sv[k]:
            j += 1
        ranks[order[k:j + 1]] = (k + j) / 2 + 1; k = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load_sets():
    T = triples(); rows = [json.loads(l) for l in open(GEN)]
    sets = {}
    for k in ("axis", "generic"):
        pos = [(r["i"], r["edit"]) for r in rows if r["kind"] == k and r["edit"]]
        sets[k] = pos
    return T, sets


def baselines(T, pos, neg_idx):
    """Per item: edit size, similarity(cur, cached), B3 flag. Higher score = accept."""
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def feats(items):
        cur = [c for _, c in items]; cached = [T[i]["query_b"] for i, _ in items]
        a = enc.encode(cur, normalize_embeddings=True); b = enc.encode(cached, normalize_embeddings=True)
        return (np.array([ndiff(cq, c) for cq, c in zip(cached, cur)]), np.sum(a * b, 1),
                np.array([b3_flag(cq, c) for cq, c in zip(cached, cur)]))
    return feats(pos), feats([(i, T[i]["query_a"]) for i in neg_idx])


def matched_subsample(pos, nd_pos, neg_idx, nd_neg, seed=0):
    rng = np.random.default_rng(seed)
    bins = lambda n: np.minimum(n, 4)
    bp, bn = bins(nd_pos), bins(nd_neg); kp, kn = [], []
    for b in (1, 2, 3, 4):
        ip, ineg = np.where(bp == b)[0], np.where(bn == b)[0]; m = min(len(ip), len(ineg))
        kp += list(rng.choice(ip, m, replace=False)); kn += list(rng.choice(ineg, m, replace=False))
    return sorted(kp), sorted(kn)


def cmd_gates():
    T, sets = load_sets(); out = {}
    for k, pos in sets.items():
        neg_idx = list(range(len(T)))
        (ndp, simp, b3p), (ndn, simn, b3n) = baselines(T, pos, neg_idx)
        res = {"n_pos": len(pos), "n_neg": len(neg_idx),
               "G1_editsize_auc": max(auc(-ndp, -ndn), auc(ndp, ndn)),
               "G2_sim_auc": max(auc(simp, simn), auc(-simp, -simn)),
               "B3_auc": auc(-b3p, -b3n), "ndiff_hist_pos": np.bincount(np.minimum(ndp, 4)).tolist(),
               "ndiff_hist_neg": np.bincount(np.minimum(ndn, 4)).tolist(),
               "b3_flag_rate_pos": float(b3p.mean()), "b3_flag_rate_neg": float(b3n.mean())}
        kp, kn = list(range(len(pos))), neg_idx
        if res["G1_editsize_auc"] > 0.60:
            sp, sn = matched_subsample(pos, ndp, neg_idx, ndn)
            kp, kn = sp, [neg_idx[j] for j in sn]
            res["matched"] = True
            res["G1_after"] = max(auc(-ndp[sp], -ndn[sn]), auc(ndp[sp], ndn[sn]))
            res["G2_after"] = max(auc(simp[sp], simn[sn]), auc(-simp[sp], -simn[sn]))
            res["B3_after"] = auc(-b3p[sp], -b3n[sn])
        else:
            res["matched"] = False
        res["main_pos"] = [pos[j] for j in kp]; res["main_neg"] = kn
        res["n_main_pos"], res["n_main_neg"] = len(kp), len(kn)
        res["G3_ok"] = len(kp) >= 150 and len(kn) >= 150
        g1, g2, b3 = ((res["G1_after"], res["G2_after"], res["B3_after"]) if res["matched"]
                      else (res["G1_editsize_auc"], res["G2_sim_auc"], res["B3_auc"]))
        res["B_star"] = max(g1, g2, b3)
        res["G1_ok"] = g1 <= 0.60
        out[k] = res
        print(k, {x: (round(v, 3) if isinstance(v, float) else v) for x, v in res.items()
                  if x not in ("main_pos", "main_neg")}, flush=True)
    GATES.write_text(json.dumps(out, indent=1))


EXTRA = [("quora_ranker_adv", "results/finetuned_verifier_model_quora_qcached_adv_ablation_text_only_adv", "text"),
         ("quora_nli_adv", "results/finetuned_verifier_model_quora_nli_qcached_adv_ablation_text_only_adv", "text"),
         ("sq_ranker_adv38", "results/finetuned_verifier_model_searchqueries_qcached_adv38_ablation_text_only_adv", "text"),
         ("sq_nli_adv38", "results/finetuned_verifier_model_searchqueries_nli_qcached_adv38_ablation_text_only_adv", "text")]


def cmd_score(models=None, out_file=None):
    from cacheverifier.cache.store import CacheEntry
    from cacheverifier.data.schema import QueryRecord
    from cacheverifier.verifiers.cross_encoder_verifier import CrossEncoderVerifier
    T = triples(); G = json.load(open(GATES))
    out = {"gates": {k: {x: v for x, v in g.items() if x not in ("main_pos", "main_neg")} for k, g in G.items()},
           "models": {}}
    for name, path, mode in (models or MODELS + MODELS_PARAPOS):
        v = CrossEncoderVerifier(model_name=path); thr = detect_decision_threshold(v)

        def sc(cur, t):
            q = cur if mode == "text" else DIFF_TEMPLATE.format(query=cur, diff=word_diff_summary(t["query_b"], cur))
            s, _ = v.score(QueryRecord(query_id="q", query=q, answer="", equivalence_id="a"),
                           CacheEntry(query_id="c", query=t["query_b"], answer=t["answer_b"], equivalence_id="b"))
            return float(s)
        neg_all = np.array([sc(t["query_a"], t) for t in T])
        res = {"threshold": thr, "mode": mode, "fa_all_pct": 100 * float(np.mean(neg_all >= thr))}
        for k, g in G.items():
            pos_items = [tuple(p) for p in g["main_pos"]]; ps = np.array([sc(e, T[i]) for i, e in pos_items])
            ns = neg_all[g["main_neg"]]
            res[k] = {"auc": auc(ps, ns), "fr_pct": 100 * float(np.mean(ps < thr)),
                      "fa_pct": 100 * float(np.mean(ns >= thr)),
                      "fa_at_fr10": 100 * float(np.mean(ns >= np.quantile(ps, 0.10))),
                      "pos_i": [i for i, _ in pos_items], "pos_scores": ps.tolist(), "neg_i": g["main_neg"],
                      "neg_scores": ns.tolist()}
        out["models"][name] = res
        print(f"{name:34s} " + "  ".join(f"{k}: AUC={res[k]['auc']:.3f} FR={res[k]['fr_pct']:.1f} "
                                         f"FA={res[k]['fa_pct']:.1f} FA@FR10={res[k]['fa_at_fr10']:.1f}"
                                         for k in G), flush=True)
        del v
    (out_file or OUT).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"gen": cmd_gen, "gates": cmd_gates, "score": cmd_score,
     "score_extra": lambda: cmd_score(EXTRA, ROOT / "results" / "redteam_matched_eval_extra.json")}[sys.argv[1]]()
