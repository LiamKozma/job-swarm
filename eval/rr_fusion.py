#!/usr/bin/env python3
"""Offline rank fusion of saved LLM orders: key = a*llm_pos + (1-a)*input_pos (ties -> llm).
JSEVAL_ROOT=<mirror> rr_fusion.py [--gated] X.json [...]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
G = "--gated" in sys.argv
rows = {r["doc_id"]: r for r in common.load_dataset()}
keep = lambda d: (not G) or bool((rows[d].get("gate") or {}).get("keep"))
A = [0.0, 0.5, 0.6, 0.7, 0.8, 1.0]
for p in [x for x in sys.argv[1:] if x.endswith(".json")]:
    r = json.load(open(p)); out = {}
    for a in A:
        nd, ar = [], []
        for L in r["per_list"]:
            ip = {d: i for i, d in enumerate(L["input_order"])}; lp = {d: i for i, d in enumerate(L["llm_order"])}
            o = [d for d in sorted(L["input_order"], key=lambda d: (a * lp[d] + (1 - a) * ip[d], lp[d])) if keep(d)]
            g = [rows[d]["gain"] for d in o]; nd.append(common.ndcg_at_k(g, g, 12))
            ar += [i + 1 for i, d in enumerate(o) if rows[d]["gain"] == 2]
        out[a] = (np.array(nd), np.mean(ar))
    base = out[0.0][0]
    print(f"{r['tag']:<28} {r['order_from']:<12} " + "  ".join(f"a={a}: {v[0].mean():.3f}/{v[1]:.1f}" for a, v in out.items()))
    for a in (0.5, 0.7):
        d = out[a][0] - out[0.0][0]; rng = np.random.default_rng(0)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
        print(f"    a={a} vs input: {d.mean():+.3f} 90%CI [{np.percentile(bs,5):+.3f},{np.percentile(bs,95):+.3f}]")
