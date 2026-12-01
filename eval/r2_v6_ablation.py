#!/usr/bin/env python3
"""Round 2: V6 query / instruction ablation on the primary pool (gated_bgfix,
126 rows). All variants scored on the POOL rows only (prodscore stretch over the
pool), so round-1 rr (GPU) and the CPU re-runs are compared like for like."""
import json, os, sys
import numpy as np
S = os.environ["LOOP"]
sys.path.insert(0, os.path.join(S, "harness")); sys.path.insert(0, os.path.join(S, "stubs"))
os.environ["JSEVAL_ROOT"] = os.path.join(S, "mirror")
import common, eval_embed
rows = common.load_dataset()
pool = common.pools(rows)[common.PRIMARY_POOL]
pid = [r["doc_id"] for r in pool]
raw = np.load(os.path.join(common.RESULTS, "r1_raw.npz")); ri = {d: i for i, d in enumerate(raw["ids"])}
v0ps = json.load(open(os.path.join(common.RESULTS, "embed_V0_prodscore.json")))["scores"]

def pct(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r / (len(x) - 1)

V5 = np.array([raw["V5V1"][ri[d]] for d in pid])
V = {"V5V1": V5, "RR[r1 GPU summary_skills base]": np.array([raw["rr"][ri[d]] for d in pid])}
for fp in sorted(os.listdir(os.path.join(S, "r2"))):
    if fp.startswith("rr_primary_") and fp.endswith(".json"):
        rr = json.load(open(os.path.join(S, "r2", fp)))
        if all(d in rr for d in pid):
            V[f"RR[{fp[11:-5]}]"] = np.array([rr[d] for d in pid])
for k in [k for k in V if k.startswith("RR")]:
    V["FUSE" + k[2:]] = 0.5 * pct(V[k]) + 0.5 * pct(V5)

def ps(arr):
    return eval_embed.prodscore(pool, {d: float(s) for d, s in zip(pid, arr)})

lab_neg = [r for r in pool if r["gain"] == 0 and (r["set"] != "background" or r.get("bg_grade"))]
def m(sc):
    pm = common.pool_metrics(pool, sc)
    pos = [sc[r["doc_id"]] for r in pool if r["gain"] > 0]
    sen = [sc[r["doc_id"]] for r in pool if r["gain"] == 0 and ((r.get("reason") or r.get("bg_reason")) == "seniority")]
    return pm["ndcg@12"], common.auc(pos, [sc[r["doc_id"]] for r in lab_neg]), common.auc(pos, sen), pm["mean_rank_apply"]

base = {d: v0ps[d] for d in pid}
ref = None
out = {}
for name, arr in V.items():
    for suf, sc in (("", {d: float(s) for d, s in zip(pid, arr)}), ("_ps", ps(arr))):
        n, a, s, ar = m(sc)
        b = common.paired_bootstrap(rows, base, {**base, **sc}, n=1000) if suf else None
        key = name + suf
        out[key] = {"ndcg12": n, "auc_lab": a, "auc_sen": s, "apply_rank": ar, "sc": sc}
        line = f"{key:44s} NDCG {n:.3f} AUClab {a:.3f} sen {s:.3f} apply {ar:.1f}"
        if b: line += f" | vs V0_ps {b['ndcg@12']['mean']:+.3f} [{b['ndcg@12']['ci90'][0]:+.3f},{b['ndcg@12']['ci90'][1]:+.3f}]"
        print(line, flush=True)
# paired: each CPU variant vs the round-1 query (same family, _ps)
for fam in ("RR", "FUSE"):
    r1 = out[f"{fam}[r1 GPU summary_skills base]_ps"]["sc"]
    for key in out:
        if key.startswith(fam + "[") and key.endswith("_ps") and "r1 GPU" not in key:
            b = common.paired_bootstrap(rows, {**base, **r1}, {**base, **out[key]["sc"]}, n=1000)
            print(f"  {key} vs {fam}[r1]_ps: dNDCG {b['ndcg@12']['mean']:+.3f} [{b['ndcg@12']['ci90'][0]:+.3f},{b['ndcg@12']['ci90'][1]:+.3f}]  dAUC {b['auc_labeled']['mean']:+.3f} [{b['auc_labeled']['ci90'][0]:+.3f},{b['auc_labeled']['ci90'][1]:+.3f}]")
json.dump({k: {kk: vv for kk, vv in v.items() if kk != "sc"} for k, v in out.items()}, open(os.path.join(S, "r2", "v6_ablation.json"), "w"), indent=1)
