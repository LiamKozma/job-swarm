#!/usr/bin/env python3
"""Round-1 combine step (CPU, agent_env.sif for the production multipliers):
turn judge_<tag>_prod.json (V7 pointwise LLM judge) into ranking variants,
fuse with the round-1 embedding scores (r1_raw.npz), emit embed_R1_V7*.json
(+ _ps = x production multipliers), and score V7 on the SAME 12 candidate
lists the listwise re-rank baseline used (rerank_llama33_prod.json).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "llama33"
NO_PS = "--no-ps" in sys.argv
rows = common.load_dataset()
ids = [r["doc_id"] for r in rows]
by_id = {r["doc_id"]: r for r in rows}
J = json.load(open(os.path.join(common.RESULTS, f"judge_{TAG}_prod.json")))
jd = {it["doc_id"]: it["obj"] for it in J["items"]}
raw = np.load(os.path.join(common.RESULTS, "r1_raw.npz"))
assert list(raw["ids"]) == ids
v0 = json.load(open(os.path.join(common.RESULTS, "embed_V0.json")))["scores"]
V0 = np.array([v0[d] for d in ids])


def pct(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r / (len(x) - 1)


def fit(o):
    return float(o["fit"]) if o else 3.0          # parse failure -> neutral


def elig_pen(o):
    if not o:
        return 0.0
    p = 0.0
    y = int(o.get("min_years_required") or 0)
    lvl = o.get("level")
    if lvl == "senior_or_above" or y >= 5:
        p += 1.5
    elif lvl == "mid" or y >= 3:
        p += 0.5
    if o.get("phd_required"):
        p += 1.0
    if o.get("bench_wet_lab"):
        p += 2.0
    if o.get("fellowship_or_contract") or lvl == "intern":
        p += 1.0
    if o.get("location_us") == "no":
        p += 1.0
    return p


F = np.array([fit(jd.get(d)) for d in ids])
E = np.array([fit(jd.get(d)) - elig_pen(jd.get(d)) for d in ids])
S = {
    "V7_fit": ("pointwise Llama-3.3-70B judge: fit 1-5 (+0.01 x rank(V0) tie-break)", F + 0.01 * pct(V0)),
    "V7_elig": ("judge fit minus structured-eligibility penalties (+ V0 tie-break)", E + 0.01 * pct(V0)),
    "V7_fuse_V0": ("0.5 rank(V7_elig) + 0.5 rank(V0 align)", 0.5 * pct(E + 0.01 * pct(V0)) + 0.5 * pct(V0)),
    "V7_fuse_V5": ("0.5 rank(V7_elig) + 0.5 rank(V5V1)", 0.5 * pct(E + 0.01 * pct(raw["V5V1"])) + 0.5 * pct(raw["V5V1"])),
    "V7_fuse_V3": ("0.5 rank(V7_elig) + 0.5 rank(V3)", 0.5 * pct(E + 0.01 * pct(raw["V3"])) + 0.5 * pct(raw["V3"])),
}
if raw["rr"].any():
    S["V67_fuse"] = ("1/3 rank(V7_elig) + 1/3 rank(RR4B) + 1/3 rank(V3)",
                     (pct(E + 0.01 * pct(raw["V3"])) + pct(raw["rr"]) + pct(raw["V3"])) / 3)
    S["V67_V5"] = ("1/3 rank(V7_elig) + 1/3 rank(RR4B) + 1/3 rank(V5V1)  (round-2 spec)",
                   (pct(E + 0.01 * pct(raw["V5V1"])) + pct(raw["rr"]) + pct(raw["V5V1"])) / 3)
    S["V67_elig_rr"] = ("0.5 rank(V7_elig) + 0.5 rank(RR4B)",
                        0.5 * pct(E + 0.01 * pct(raw["V5V1"])) + 0.5 * pct(raw["rr"]))

lb = open(os.path.join(common.RESULTS, "leaderboard.tsv"), "a")


def emit(name, desc, arr):
    scores = {d: float(s) for d, s in zip(ids, arr)}
    res = {"variant": name, "desc": desc, "spec": {"round": 1, "name": name}, **common.score_all(rows, scores),
           "scores": {d: round(s, 6) for d, s in scores.items()}}
    json.dump(res, open(os.path.join(common.RESULTS, f"embed_{name}.json"), "w"), indent=1)
    print("\n".join(common.summary_lines(name, desc, res)), flush=True)
    lb.write(common.leaderboard_row("r1combine", name, res, res["spec"]))
    return scores


for name, (desc, arr) in S.items():
    sc = emit(f"R1_{name}", desc, arr)
    if not NO_PS:
        import eval_embed
        ps = eval_embed.prodscore(rows, sc)
        emit(f"R1_{name}_ps", desc + " x production multipliers", np.array([ps[d] for d in ids]))
lb.close()

# ---- same 12 lists as the listwise baseline
rl = json.load(open(os.path.join(common.RESULTS, "rerank_llama33_prod.json")))


def lmetrics(order):
    gains = [by_id[d]["gain"] for d in order]
    out = {f"ndcg@{k}": common.ndcg_at_k(gains, gains, k) for k in (12, 24)}
    pos = [i for i, g in enumerate(gains) if g > 0]
    neg = [i for i, g in enumerate(gains) if g == 0]
    pr = [(p, n) for p in pos for n in neg]
    out["pair_acc"] = sum(p < n for p, n in pr) / len(pr) if pr else float("nan")
    out["apply_ranks"] = [i + 1 for i, d in enumerate(order) if by_id[d].get("grade") == "apply"]
    return out


sd = {n: dict(zip(ids, arr)) for n, (_, arr) in S.items()}
L = {"input": [], "listwise_llm": [], "listwise_blend": []}
for n in sd:
    L[n] = []
for pl in rl["per_list"]:
    L["input"].append(pl["input"])
    L["listwise_llm"].append(pl["llm"])
    L["listwise_blend"].append(pl["blend"])
    for n, s in sd.items():
        L[n].append(lmetrics(sorted(pl["input_order"], key=lambda d: -s[d])))
agg = {}
for k, v in L.items():
    agg[k] = {m: float(np.mean([x[m] for x in v])) for m in ("ndcg@12", "ndcg@24", "pair_acc")}
    ar = [a for x in v for a in x["apply_ranks"]]
    agg[k]["mean_rank_apply"] = float(np.mean(ar)) if ar else float("nan")
# paired bootstrap over lists: V7 vs listwise LLM
rng = np.random.default_rng(0)
boot = {}
for n in sd:
    d = np.array([a["ndcg@12"] - b["ndcg@12"] for a, b in zip(L[n], L["listwise_llm"])])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    boot[n] = {"mean": float(d.mean()), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]}
out = {"lists_agg": agg, "vs_listwise_llm_ndcg12": boot,
       "judge_stats": {k: v for k, v in J.items() if k != "items"}}
json.dump(out, open(os.path.join(common.RESULTS, f"r1_lists_{TAG}.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

# ---- production-multiplier versions of the pre-loop resume variants (for a like-for-like comparison)
if not NO_PS:
    import eval_embed
    for old in ("R1_resume", "I2_instruct_resume", "S2_bge_large"):
        fp = os.path.join(common.RESULTS, f"embed_{old}.json")
        if os.path.exists(fp):
            sc = json.load(open(fp))["scores"]
            ps = eval_embed.prodscore(rows, sc)
            lb = open(os.path.join(common.RESULTS, "leaderboard.tsv"), "a")
            emit(f"{old}_ps", f"{old} x production multipliers", np.array([ps[d] for d in ids]))
            lb.close()
