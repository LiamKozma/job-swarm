"""Round 2: V6 fusion weight w in align = 1 + w*rank(rr) + (1-w)*rank(V5V1), on the fresh
set (all 96 and the 70 random board rows only) and on the tuning pool (r1 GPU rr), all _ps."""
import json, os, sys
import numpy as np
S = os.environ["LOOP"]
sys.path.insert(0, os.path.join(S, "harness")); sys.path.insert(0, os.path.join(S, "stubs"))
os.environ["JSEVAL_ROOT"] = os.path.join(S, "mirror")
import common, eval_embed
def pct(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r / (len(x) - 1)
def boot(rows, a, b, n=2000):
    rng = np.random.default_rng(0); d = []
    for _ in range(n):
        idx = rng.integers(0, len(rows), len(rows))
        s2 = [dict(rows[i], doc_id=f"{rows[i]['doc_id']}#{j}") for j, i in enumerate(idx)]
        g = lambda sc: common.pool_metrics(s2, {x["doc_id"]: sc[x["doc_id"].split("#")[0]] for x in s2})["ndcg@12"]
        d.append(g(b) - g(a))
    return np.mean(d), np.percentile(d, 5), np.percentile(d, 95)
# fresh
rows = json.load(open(os.path.join(S, "r2", "fresh", "fresh_all.json")))
G = json.load(open(os.path.join(S, "r2", "fresh", "fresh_grades.json")))
for r in rows:
    g = G[r["doc_id"][:10]]; r["grade"], r["reason"], r["gain"] = g["grade"], g["reason"], {"apply": 2, "stretch": 1, "reject": 0}[g["grade"]]
Z = np.load(os.path.join(S, "r2", "fresh", "fresh_emb.npz")); F = Z["F"]
raw = np.load(os.path.join(common.RESULTS, "r1_raw.npz"))
board = np.array([r["set"] == "fresh_board" for r in rows])
neg = (F @ raw["QN"].T).max(1); tau = np.median(neg[board])
v5 = 0.5 * (F @ raw["QRi"]) + 0.5 * (F @ raw["QLi"].T).max(1) - 0.5 * np.maximum(0, neg - tau)
rr = json.load(open(os.path.join(S, "r2", "rr_fresh_persona_base.json"))); rr = np.array([rr[r["doc_id"]] for r in rows])
pvec = np.load(os.path.join(common.PROFILE_CACHE, "profile.npy")); pfac = np.load(os.path.join(common.PROFILE_CACHE, "profile_facets.npy"))
v0 = np.array([common.alignment_score(v, pvec, pfac) for v in F])
def run(rows_, v0_, v5_, rr_, label):
    ids = [r["doc_id"] for r in rows_]
    ps = lambda arr: eval_embed.prodscore(rows_, {d: float(s) for d, s in zip(ids, arr)})
    base = ps(v0_); ref5 = ps(v5_)
    print(f"--- {label}: n={len(rows_)} pos={sum(r['gain']>0 for r in rows_)}  V0_ps {common.pool_metrics(rows_, base)['ndcg@12']:.3f}  V5V1_ps {common.pool_metrics(rows_, ref5)['ndcg@12']:.3f}")
    for w in (0.5, 0.75, 1.0):
        sc = ps(w * pct(rr_) + (1 - w) * pct(v5_))
        m = common.pool_metrics(rows_, sc)["ndcg@12"]; a = boot(rows_, base, sc); b = boot(rows_, ref5, sc)
        print(f"  w={w:.2f} NDCG {m:.3f}  vs V0_ps {a[0]:+.3f} [{a[1]:+.3f},{a[2]:+.3f}]  vs V5V1_ps {b[0]:+.3f} [{b[1]:+.3f},{b[2]:+.3f}]", flush=True)
run(rows, v0, v5, rr, "fresh all 96")
bi = [i for i in range(len(rows)) if board[i]]
run([rows[i] for i in bi], v0[bi], v5[bi], rr[bi], "fresh board-only 70 (random, not pre-selected by production)")
# tuning pool
drows = common.load_dataset(); pool = common.pools(drows)[common.PRIMARY_POOL]; ri = {d: i for i, d in enumerate(raw["ids"])}
p0 = json.load(open(os.path.join(common.RESULTS, "embed_V0.json")))["scores"]
run(pool, np.array([p0[r["doc_id"]] for r in pool]), np.array([raw["V5V1"][ri[r["doc_id"]]] for r in pool]),
    np.array([raw["rr"][ri[r["doc_id"]]] for r in pool]), "tuning pool gated_bgfix 126 (r1 GPU rr, pool-level stretch)")
# AUC / seniority on fresh subsets
def aucs(rows_, sc):
    pos = [sc[r["doc_id"]] for r in rows_ if r["gain"] > 0]
    return (common.auc(pos, [sc[r["doc_id"]] for r in rows_ if r["gain"] == 0]),
            common.auc(pos, [sc[r["doc_id"]] for r in rows_ if r["reason"] == "seniority"]),
            common.pool_metrics(rows_, sc)["mean_rank_apply"])
for label, sel in (("fresh all", list(range(len(rows)))), ("board-only", bi), ("report-only", [i for i in range(len(rows)) if not board[i]])):
    R = [rows[i] for i in sel]; ids = [r["doc_id"] for r in R]
    ps = lambda arr: eval_embed.prodscore(R, {d: float(s) for d, s in zip(ids, arr)})
    base = ps(v0[sel])
    for name, arr in (("V0_ps", v0[sel]), ("V5V1_ps", v5[sel]), ("V6fuse.5_ps", 0.5 * pct(rr[sel]) + 0.5 * pct(v5[sel])), ("V6rr_ps", rr[sel])):
        sc = ps(arr); a, s, ar = aucs(R, sc); nd = common.pool_metrics(R, sc)["ndcg@12"]
        b = boot(R, base, sc) if name != "V0_ps" else (0, 0, 0)
        print(f"{label:12s} {name:12s} NDCG {nd:.3f} AUC {a:.3f} sen {s:.3f} applyRank {ar:.1f}  dNDCG vs V0_ps {b[0]:+.3f} [{b[1]:+.3f},{b[2]:+.3f}]")
