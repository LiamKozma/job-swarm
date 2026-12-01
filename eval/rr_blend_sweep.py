#!/usr/bin/env python3
"""Offline: re-blend saved LLM orders with the production _blend_rerank at several weights.
JSEVAL_ROOT=<mirror> rr_blend_sweep.py rerank_X.json [...]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
rows = {r["doc_id"]: r for r in common.load_dataset()}
W = [0, 0.15, 0.3, 0.5, 1.0, 3.0, "llm"]
for p in sys.argv[1:]:
    r = json.load(open(p))
    sc = json.load(open(os.path.join(common.RESULTS, f"embed_{r['order_from']}.json")))["scores"]
    out = []
    for w in W:
        nd, ar = [], []
        for L in r["per_list"]:
            lo = L["llm_order"]
            if w == "llm":
                order = lo
            else:
                n = len(lo)
                s = {d: sc[d] * (1 + w * (1 - 2 * i / (n - 1))) for i, d in enumerate(lo)}
                order = sorted(lo, key=lambda d: -s[d])
            g = [rows[d]["gain"] for d in order]
            nd.append(common.ndcg_at_k(g, g, 12))
            ar += [i + 1 for i, d in enumerate(order) if rows[d].get("grade") == "apply"]
        out.append(f"w={w}: {np.mean(nd):.3f}/{np.mean(ar):.1f}")
    print(f"{r['tag']:<26} {r['order_from']:<13} NDCG12/applyRank  " + "  ".join(out))
