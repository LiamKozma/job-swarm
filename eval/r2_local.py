#!/usr/bin/env python3
"""Round 2, GPU-free part: V5V1 lambda sweep on the stored production posting
vectors (prod_emb.npy) + the round-1 query vectors (r1_raw.npz)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, eval_embed  # noqa

rows = common.load_dataset(); ids = [r["doc_id"] for r in rows]
raw = np.load(os.path.join(common.RESULTS, "r1_raw.npz"))
assert list(raw["ids"]) == ids
E = np.load(os.path.join(common.DATA, "prod_emb.npy")).astype(np.float32)
eid = json.load(open(os.path.join(common.DATA, "prod_emb_ids.json")))
pos = {d: i for i, d in enumerate(eid)}
P = np.stack([E[pos[d]] for d in ids]); P /= np.linalg.norm(P, axis=1, keepdims=True)
QRi, QLi, QN = raw["QRi"], raw["QLi"], raw["QN"]
extra = os.environ.get("QN_EXTRA")
if extra:
    QN = np.vstack([QN, np.load(extra)])
gate = np.array([bool((r.get("gate") or {}).get("keep")) for r in rows])

def v5(lam, QN=QN):
    neg = (P @ QN.T).max(1); tau = float(np.median(neg[gate]))
    return 0.5 * (P @ QRi) + 0.5 * (P @ QLi.T).max(1) - lam * np.maximum(0, neg - tau)

from scipy.stats import spearmanr
print("repro V5V1 (stored vecs) vs r1 V5V1 spearman", spearmanr(v5(0.5), raw["V5V1"]).correlation)
base = json.load(open(os.path.join(common.RESULTS, "embed_V0_prodscore.json")))["scores"]
ref = json.load(open(os.path.join(common.RESULTS, "embed_R1_V5V1_ps.json")))["scores"]
out = {}
tags = [(f"lam{l}", l, QN) for l in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)]
if extra:
    tags += [(f"N5_lam{l}", l, QN) for l in (0.5, 0.75, 1.0)]
    tags = [t for t in tags if not t[0].startswith("lam") or t[1] in (0.5,)]  # keep lam0.5 4-proto ref below
for name, lam, q in tags:
    q_ = q if name.startswith("N5") else raw["QN"]
    a = v5(lam, q_)
    sc = {d: float(s) for d, s in zip(ids, a)}
    ps = eval_embed.prodscore(rows, sc)
    m = common.score_all(rows, ps); pp = m["pools"][common.PRIMARY_POOL]
    b0 = common.paired_bootstrap(rows, base, ps, n=1000)
    b1 = common.paired_bootstrap(rows, ref, ps, n=1000)
    out[name] = {"ndcg12": pp["ndcg@12"], "auc_lab": m["fit"]["auc_fit_labeled_all"],
                 "auc_sen": m["fit"]["auc_rel_vs_seniority"], "apply_rank": pp["mean_rank_apply"],
                 "vsV0ps": b0["ndcg@12"], "vsV5V1ps": b1["ndcg@12"], "auc_vsV0ps": b0["auc_labeled"]}
    o = out[name]
    print(f"{name:12s} ndcg {o['ndcg12']:.3f} aucLab {o['auc_lab']:.3f} sen {o['auc_sen']:.3f} apply {o['apply_rank']:.1f} "
          f"| vsV0ps {o['vsV0ps']['mean']:+.3f} [{o['vsV0ps']['ci90'][0]:+.3f},{o['vsV0ps']['ci90'][1]:+.3f}] "
          f"| vsV5V1ps {o['vsV5V1ps']['mean']:+.3f} [{o['vsV5V1ps']['ci90'][0]:+.3f},{o['vsV5V1ps']['ci90'][1]:+.3f}]", flush=True)
json.dump(out, open(os.environ.get("R2OUT", "/dev/null"), "w"), indent=1)
