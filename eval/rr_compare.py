#!/usr/bin/env python3
"""Paired comparison of rerank result JSONs (same --seed/--lists/--order-from => identical lists).
usage: JSEVAL_ROOT=<mirror> rr_compare.py BASE.json OTHER.json [...] [--gated] [--w 0.15]
--gated : drop every posting the production gate removes (_posting_gate keep=False: non-US, programs/
          fellowships, big-pharma, dropped boards) from each list before scoring - the rerank never sees them
          in production. Relative order of the survivors is unchanged.
--w W   : blend weight for the 'blend' condition (production 0.15), recomputed offline."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
GATED = "--gated" in sys.argv
W = float(sys.argv[sys.argv.index("--w") + 1]) if "--w" in sys.argv else 0.15
args = [x for i, x in enumerate(sys.argv[1:], 1) if x.endswith(".json")]
rows = {r["doc_id"]: r for r in common.load_dataset()}
keep = lambda d: (not GATED) or bool((rows[d].get("gate") or {}).get("keep"))
_sc = {}
def scores(of):
    if of not in _sc:
        _sc[of] = json.load(open(os.path.join(common.RESULTS, f"embed_{of}.json")))["scores"] if of != "random" else {}
    return _sc[of]
def m(order):
    g = [rows[d]["gain"] for d in order]
    pos = [i for i, x in enumerate(g) if x > 0]; neg = [i for i, x in enumerate(g) if x == 0]
    pr = [(p, n) for p in pos for n in neg]
    return {"ndcg@12": common.ndcg_at_k(g, g, 12), "pair_acc": sum(p < n for p, n in pr) / len(pr) if pr else np.nan,
            "apply": [i + 1 for i, d in enumerate(order) if rows[d]["gain"] == 2]}
def per_list(r):
    sc = scores(r["order_from"]); out = []
    for L in r["per_list"]:
        lo = L["llm_order"]; n = len(lo)
        s = {d: sc.get(d, 1.0) * (1 + W * (1 - 2 * i / (n - 1))) for i, d in enumerate(lo)}
        bl = sorted(lo, key=lambda d: -s[d])
        f = lambda o: [d for d in o if keep(d)]
        out.append({"input": m(f(L["input_order"])), "llm": m(f(lo)), "blend": m(f(bl))})
    return out
def agg(pl, c, k):
    if k == "apply":
        a = [x for p in pl for x in p[c]["apply"]]; return np.mean(a) if a else np.nan
    return np.nanmean([p[c][k] for p in pl])
res = [(json.load(open(p))) for p in args]
pls = [per_list(r) for r in res]
print(f"{'gated' if GATED else 'all-rows'} scoring, blend w={W}")
for r, pl in zip(res, pls):
    print(f"{r['tag']:<30} {r.get('mode','listwise')[:5]:<5} seed={r['seed']} in={r['order_from']:<12} NDCG12 in {agg(pl,'input','ndcg@12'):.3f} "
          f"llm {agg(pl,'llm','ndcg@12'):.3f} blend {agg(pl,'blend','ndcg@12'):.3f} | pair {agg(pl,'llm','pair_acc'):.3f} | "
          f"applyRank in {agg(pl,'input','apply'):.2f} llm {agg(pl,'llm','apply'):.2f} blend {agg(pl,'blend','apply'):.2f} | "
          f"jsonfail {r['json_fail_rate']:.3f} partial {r['partial_rate']:.3f} txerr {r['transport_error_rate']:.3f} | "
          f"call {r['mean_call_secs']:.2f}s x{r['windows']} conc={r.get('concurrency',0)} wall {r['wall_secs']:.0f}s")
base, bpl = res[0], pls[0]
for r, pl in zip(res[1:], pls[1:]):
    same = len(r["per_list"]) == len(base["per_list"]) and all(
        p["input_order"] == q["input_order"] for p, q in zip(r["per_list"], base["per_list"]))
    if not same:
        print(f"  {r['tag']}: different lists from {base['tag']} - unpaired"); continue
    for c in ("llm", "blend"):
        d = np.array([p[c]["ndcg@12"] - q[c]["ndcg@12"] for p, q in zip(pl, bpl)])
        rng = np.random.default_rng(0)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
        lo, hi = np.percentile(bs, [5, 95])
        print(f"  {r['tag']} - {base['tag']} [{c} NDCG@12] {d.mean():+.3f} 90%CI [{lo:+.3f},{hi:+.3f}] P(>0) {np.mean(bs>0):.2f}")
