#!/usr/bin/env python3
"""Round 2 overfit guard: score the 96 FRESH hand-graded postings (not in the
tuning dataset) with V0_prodscore vs the round-1 winner V5V1_ps (+ lambda / 5th
prototype / V6 variants when their inputs exist). Paired bootstrap over items."""
import json, os, sys
import numpy as np
S = os.environ["LOOP"]
sys.path.insert(0, os.path.join(S, "harness")); sys.path.insert(0, os.path.join(S, "stubs"))
os.environ["JSEVAL_ROOT"] = os.path.join(S, "mirror")
import common, eval_embed
rows = json.load(open(os.path.join(S, "r2", "fresh", "fresh_all.json")))
G = json.load(open(os.path.join(S, "r2", "fresh", "fresh_grades.json")))
GAIN = {"apply": 2, "stretch": 1, "reject": 0}
for r in rows:
    g = G[r["doc_id"][:10]]; r["grade"], r["reason"], r["gain"] = g["grade"], g["reason"], GAIN[g["grade"]]
ids = [r["doc_id"] for r in rows]
Z = np.load(os.path.join(S, "r2", "fresh", "fresh_emb.npz"))
assert list(Z["ids"]) == ids
F = Z["F"]
raw = np.load(os.path.join(common.RESULTS, "r1_raw.npz"))
QRi, QLi, QN = raw["QRi"], raw["QLi"], raw["QN"]
pvec = np.load(os.path.join(common.PROFILE_CACHE, "profile.npy")); pfac = np.load(os.path.join(common.PROFILE_CACHE, "profile_facets.npy"))
board = np.array([r["set"] == "fresh_board" for r in rows])

def v5(lam=0.5, qn=QN):
    neg = (F @ qn.T).max(1); tau = float(np.median(neg[board]))
    return 0.5 * (F @ QRi) + 0.5 * (F @ QLi.T).max(1) - lam * np.maximum(0, neg - tau)

def pct(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r / (len(x) - 1)

V = {"V0": np.array([common.alignment_score(v, pvec, pfac) for v in F]),
     "V5V1": v5(0.5), "V5V1_lam1": v5(1.0), "V5V1_lam0.75": v5(0.75), "V5V1_noN": v5(0.0)}
for j, nm in enumerate(Z["QX_names"]):
    V[f"V5V1_N+{nm}"] = v5(0.5, np.vstack([QN, Z["QX"][j:j + 1]]))
V["V5V1_N+both"] = v5(0.5, np.vstack([QN, Z["QX"]]))
for fp in sorted(os.listdir(os.path.join(S, "r2"))):
    if fp.startswith("rr_fresh_") and fp.endswith(".json"):
        rr = json.load(open(os.path.join(S, "r2", fp)))
        if all(d in rr for d in ids):
            tag = fp[len("rr_fresh_"):-5]
            V[f"V6rr[{tag}]"] = np.array([rr[d] for d in ids])
            V[f"V6fuse[{tag}]"] = 0.5 * pct(V[f"V6rr[{tag}]"]) + 0.5 * pct(V["V5V1"])

def ps(arr):
    sc = {d: float(s) for d, s in zip(ids, arr)}
    return eval_embed.prodscore(rows, sc)

def metrics(sc):
    m = common.pool_metrics(rows, sc)
    pos = [sc[r["doc_id"]] for r in rows if r["gain"] > 0]
    m["auc"] = common.auc(pos, [sc[r["doc_id"]] for r in rows if r["gain"] == 0])
    m["auc_sen"] = common.auc(pos, [sc[r["doc_id"]] for r in rows if r["reason"] == "seniority"])
    m["auc_wf"] = common.auc(pos, [sc[r["doc_id"]] for r in rows if r["reason"] == "wrong-field"])
    return m

def boot(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed); dn, da = [], []
    for _ in range(n):
        idx = rng.integers(0, len(rows), len(rows))
        s2 = [dict(rows[i], doc_id=f"{rows[i]['doc_id']}#{j}") for j, i in enumerate(idx)]
        sa = {x["doc_id"]: a[x["doc_id"].split("#")[0]] for x in s2}; sb = {x["doc_id"]: b[x["doc_id"].split("#")[0]] for x in s2}
        dn.append(common.pool_metrics(s2, sb)["ndcg@12"] - common.pool_metrics(s2, sa)["ndcg@12"])
        p = [x for x in s2 if x["gain"] > 0]; q = [x for x in s2 if x["gain"] == 0]
        da.append(common.auc([sb[x["doc_id"]] for x in p], [sb[x["doc_id"]] for x in q]) - common.auc([sa[x["doc_id"]] for x in p], [sa[x["doc_id"]] for x in q]))
    f = lambda v: {"mean": float(np.mean(v)), "ci90": [float(np.percentile(v, 5)), float(np.percentile(v, 95))], "p_better": float(np.mean(np.array(v) > 0))}
    return {"ndcg@12": f(dn), "auc": f(da)}

out = {"n": len(rows), "n_pos": int(sum(r["gain"] > 0 for r in rows)), "n_apply": sum(r["grade"] == "apply" for r in rows), "variants": {}}
S0 = {}
for name, arr in V.items():
    S0[name] = {d: float(s) for d, s in zip(ids, arr)}
    S0[name + "_ps"] = ps(arr)
base_ps, base_raw = S0["V0_ps"], S0["V0"]
m0 = metrics(base_ps)
print(f"fresh n={out['n']} pos={out['n_pos']} apply={out['n_apply']}  chance NDCG@12 {m0['rand_ndcg@12']:.3f} P@12 {m0['rand_p@12']:.3f}")
for name, sc in S0.items():
    m = metrics(sc)
    ref = base_ps if name.endswith("_ps") else base_raw
    b = boot(ref, sc) if sc is not ref else None
    b5 = boot(S0["V5V1_ps"], sc) if name.endswith("_ps") and name != "V5V1_ps" else None
    out["variants"][name] = {"ndcg@12": m["ndcg@12"], "p@12": m["p@12"], "auc": m["auc"], "auc_sen": m["auc_sen"], "auc_wf": m["auc_wf"],
                             "mean_rank_apply": m["mean_rank_apply"], "vs_V0": b, "vs_V5V1_ps": b5, "top12": m["top12"]}
    s = f"{name:32s} NDCG {m['ndcg@12']:.3f} P@12 {m['p@12']:.2f} AUC {m['auc']:.3f} sen {m['auc_sen']:.3f} wf {m['auc_wf']:.3f} applyRank {m['mean_rank_apply']:.1f}"
    if b: s += f" | vs V0{'_ps' if name.endswith('_ps') else ''} dNDCG {b['ndcg@12']['mean']:+.3f} [{b['ndcg@12']['ci90'][0]:+.3f},{b['ndcg@12']['ci90'][1]:+.3f}] dAUC {b['auc']['mean']:+.3f} [{b['auc']['ci90'][0]:+.3f},{b['auc']['ci90'][1]:+.3f}]"
    if b5: s += f" | vs V5V1_ps {b5['ndcg@12']['mean']:+.3f} [{b5['ndcg@12']['ci90'][0]:+.3f},{b5['ndcg@12']['ci90'][1]:+.3f}]"
    print(s, flush=True)
json.dump(out, open(os.path.join(S, "r2", "fresh_eval.json"), "w"), indent=1)
