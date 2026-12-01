#!/usr/bin/env python3
"""Listwise LLM re-rank eval: runs the swarm's OWN re-rank code
(prod_code/js_graph.py: _RERANK_SYSTEM_PROMPT, _rank_window, _rerank_postings,
_requirements_excerpt, _candidate_persona) against an OpenAI-compatible vLLM
endpoint, over candidate lists built from the labeled set, and scores the
resulting order against the hand grades.

Candidate lists mimic the nightly head (JOB_SWARM_RERANK_N = 24): each list
draws --n-pos positives (graded apply/stretch + recall), --n-neg labeled fit
negatives (graded wrong-field/seniority rejects) and --n-bg gate-kept
background postings (presumed negative), then orders them by the V0 embedding
score (results/embed_V0.json) exactly as production hands the model its
score-sorted head. Filter-concern rejects (geo/bench/contract/dup) are left
out by default - the gates remove them before the re-rank ever runs.

Reports per condition (input order / LLM order / production blend w=0.15):
NDCG@12, NDCG@24, pairwise accuracy (pos above neg), mean rank of 'apply'
items; plus JSON failure rate per window (unparseable / no 'order' list),
partial-permutation rate (model dropped or invented numbers), latency.

Usage (inside agent_env.sif, with vLLM listening):
  python3 eval_rerank.py --url http://localhost:8000/v1/chat/completions \
      --model /data/models/llama-3.3-70b-instruct-awq [--lists 12] [--seed 7] \
      [--persona prod|resume] [--prompt-file my_prompt.txt] [--tag NAME]
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=os.environ.get("VLLM_URL", "http://localhost:8000/v1/chat/completions"))
ap.add_argument("--model", default=os.environ.get("VLLM_MODEL", "/data/models/llama-3.3-70b-instruct-awq"))
ap.add_argument("--lists", type=int, default=12)
ap.add_argument("--n-pos", type=int, default=8)
ap.add_argument("--n-neg", type=int, default=6)
ap.add_argument("--n-bg", type=int, default=10)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--order-from", default="V0_stored", help="embed variant whose scores give the input order ('random' allowed)")
ap.add_argument("--persona", default="prod", choices=["prod", "resume"],
                help="prod = what the nightly sees on sapelo2 (no resume.tex reachable -> CANDIDATE_PERSONA); "
                     "resume = _persona_from_tex(inputs/resume.tex)")
ap.add_argument("--prompt-file", default=None, help="replace _RERANK_SYSTEM_PROMPT (loop iterations)")
ap.add_argument("--window", type=int, default=5)
ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--iters", type=int, default=2)
ap.add_argument("--blend-w", type=float, default=0.15)
ap.add_argument("--tag", default=None)
ap.add_argument("--structured", action="store_true",
                help="round 2: replace query_vllm's legacy guided_json (ignored by vLLM 0.22) with the "
                     "llm_patch ladder: structured_outputs -> response_format json_schema -> unguided")
ap.add_argument("--dataset", default=None)
ap.add_argument("--concurrency", type=int, default=0,
                help="09-30: >0 runs the lists concurrently with this many LLM calls in flight "
                     "(windows inside a list stay sequential, as in production). Same lists as serial.")
ap.add_argument("--excerpt-n", type=int, default=600, help="_requirements_excerpt length (prod 600)")
ap.add_argument("--excerpt-cap", type=int, default=620, help="per-item char cap in the window listing (prod 620)")
ap.add_argument("--mode", default="listwise", choices=["listwise", "pointwise"],
                help="pointwise: one call per posting -> {grade, score 0-100}; order by score (prompt: --prompt-file)")
a = ap.parse_args()

# ---- import the production module against harness-only paths --------------
os.environ["VLLM_URL"] = a.url
os.environ["VLLM_MODEL"] = a.model
os.environ.setdefault("JOB_SWARM_DB", os.path.join(common.ROOT, "db", "job_swarm.snap.db"))
os.environ.setdefault("JOB_SWARM_DATA", os.path.join(common.ROOT, "scratch_data"))
os.environ.setdefault("JOB_SWARM_REPORTS", os.path.join(common.ROOT, "scratch_reports"))
os.environ["JOB_SWARM_PROFILE_DIR"] = common.PROFILE_DIR    # no resume.tex there (= prod)
if a.persona == "resume":
    os.environ["JOB_SWARM_RESUME_TEX"] = common.RESUME_TEX
else:
    os.environ.pop("JOB_SWARM_RESUME_TEX", None)
sys.path.insert(0, common.PROD_CODE)
import js_graph  # noqa: E402

if a.prompt_file and a.mode == "listwise":
    js_graph._RERANK_SYSTEM_PROMPT = open(a.prompt_file).read()
if a.concurrency > 0:
    js_graph._LLM_SEMAPHORE = asyncio.Semaphore(a.concurrency)
if a.excerpt_cap != 620:
    import inspect, textwrap
    _src = textwrap.dedent(inspect.getsource(js_graph._rank_window)).replace("[:620]", f"[:{a.excerpt_cap}]")
    exec(compile(_src, js_graph.__file__, "exec"), js_graph.__dict__)

_POINT_SCHEMA = {"type": "object",
                 "properties": {"grade": {"type": "string", "enum": ["apply", "stretch", "reject"]},
                                "score": {"type": "integer"}},
                 "required": ["grade", "score"]}
_POINT_PROMPT = open(a.prompt_file).read() if (a.prompt_file and a.mode == "pointwise") else None


async def _pointwise(items, persona):
    """One call per posting; returns items sorted by model score (stable on input order)."""
    async def one(it):
        user = (f"CANDIDATE PROFILE:\n{persona}\n\nPOSTING:\n{(it.get('title') or '').strip()[:90]}"
                + (f" [{it['elig']}]" if it.get("elig") else "")
                + f" :: {(it.get('excerpt') or '').strip()[:a.excerpt_cap]}")
        raw = await js_graph.query_vllm(_POINT_PROMPT, user, max_tokens=120, schema=_POINT_SCHEMA)
        obj = js_graph._extract_json(raw) or {}
        try:
            sc = float(obj.get("score"))
        except (TypeError, ValueError, AttributeError):
            sc = -1.0
        return sc
    scores = await asyncio.gather(*[one(it) for it in items])
    for it, sc in zip(items, scores):
        it["pw_score"] = sc
    idx = sorted(range(len(items)), key=lambda i: (-scores[i], i))
    return [items[i] for i in idx]

# capture every raw model answer for the failure accounting
CALLS = []
_orig_query = js_graph.query_vllm


async def _logged_query(system_prompt, user_prompt, max_tokens=1200, schema=None, critic=False):
    t0 = time.time()
    raw = await _orig_query(system_prompt, user_prompt, max_tokens=max_tokens, schema=schema, critic=critic)
    if "\nPOSTING:\n" in user_prompt:
        n = -1                                   # pointwise call
    else:
        listing = user_prompt.split("\nPOSTINGS", 1)[-1]
        n = len(re.findall(r"(?m)^\d+\. ", listing))
    CALLS.append({"raw": raw, "secs": round(time.time() - t0, 2), "n_items": n})
    return raw

js_graph.query_vllm = _logged_query

if a.structured:
    import aiohttp

    async def _structured_query(system_prompt, user_prompt, max_tokens=1200, schema=None, critic=False):
        """= loop/llm_patch query_vllm (same payload as production otherwise)."""
        async def _once(extra):
            payload = {"model": a.model, "messages": [{"role": "system", "content": system_prompt},
                                                      {"role": "user", "content": user_prompt}],
                       "temperature": 0.2, "max_tokens": max_tokens, **extra}
            async with js_graph._LLM_SEMAPHORE:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
                    async with session.post(a.url, json=payload) as resp:
                        data = await resp.json()
                        return data["choices"][0]["message"]["content"]
        if schema is not None:
            for extra in ({"structured_outputs": {"json": schema}},
                          {"response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}}):
                try:
                    return await _once(extra)
                except Exception:
                    continue
        try:
            return await _once({})
        except Exception as e:  # noqa: BLE001
            return f"Error connecting to vLLM: {e}"

    _orig_query = _structured_query


def classify(call):
    raw, n = call["raw"], call["n_items"]
    if raw.startswith("Error connecting to vLLM"):
        return "transport_error"
    obj = js_graph._extract_json(raw)
    if n == -1:
        try:
            float(obj.get("score"))
            return "ok" if obj.get("grade") in ("apply", "stretch", "reject") else "partial"
        except (TypeError, ValueError, AttributeError):
            return "json_fail"
    if not isinstance(obj, dict) or not isinstance(obj.get("order"), list):
        return "json_fail"
    try:
        vals = [int(v) for v in obj["order"]]
    except (TypeError, ValueError):
        return "json_fail"
    if sorted(vals) == list(range(1, n + 1)):
        return "ok"
    return "partial"          # dropped / duplicated / out-of-range numbers (code repairs it)


def probe_guided():
    """Is guided_json honoured by this server? (production silently falls back when not)."""
    import urllib.request
    body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": "Return {\"order\": [2, 1]}"}],
                       "max_tokens": 30, "temperature": 0, "guided_json": js_graph._RERANK_SCHEMA}).encode()
    req = urllib.request.Request(a.url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read())
        return {"accepted": "choices" in d, "sample": d.get("choices", [{}])[0].get("message", {}).get("content", "")[:80]}
    except Exception as e:  # noqa: BLE001
        return {"accepted": False, "error": repr(e)[:200]}


def elig(r):
    """Production eligibility header (js_graph compile step, minus ghost stats)."""
    ex = r["extra"] or {}
    g = r.get("gate") or {}
    hc = js_graph._hard_constraints(r["text"], r["title"])[1]
    return " · ".join(x for x in (
        ex.get("location"), f"{int(r.get('days_open') or 0)}d open",
        (g.get("tags") or [None])[0],
        "; ".join(hc or []) or None) if x)


def metrics(order, rows_by_id, k_list=(12, 24)):
    gains = [rows_by_id[d]["gain"] for d in order]
    out = {f"ndcg@{k}": common.ndcg_at_k(gains, gains, k) for k in k_list}
    pos = [i for i, g in enumerate(gains) if g > 0]
    neg = [i for i, g in enumerate(gains) if g == 0]
    pairs = [(p, n) for p in pos for n in neg]
    out["pair_acc"] = (sum(1 for p, n in pairs if p < n) / len(pairs)) if pairs else float("nan")
    ar = [i + 1 for i, d in enumerate(order) if rows_by_id[d].get("grade") == "apply"]
    out["apply_ranks"] = ar
    return out


async def main():
    rows = common.load_dataset(a.dataset)
    by_id = {r["doc_id"]: r for r in rows}
    pos = [r for r in rows if r["gain"] > 0]
    neg = [r for r in rows if r["set"] == "graded" and r["grade"] == "reject" and r["reason"] in common.FIT_NEG_REASONS]
    bg = [r for r in rows if r["set"] == "background" and (r.get("gate") or {}).get("keep")
          and r.get("bg_grade") not in ("apply", "stretch")]
    score = None
    if a.order_from != "random":
        score = json.load(open(os.path.join(common.RESULTS, f"embed_{a.order_from}.json")))["scores"]
    rng = random.Random(a.seed)
    persona = js_graph._candidate_persona(None)
    guided = probe_guided()
    print(f"[rerank] model {a.model}  guided_json probe: {guided}", flush=True)
    print(f"[rerank] pools: pos {len(pos)}  labeled-neg {len(neg)}  gate-kept bg {len(bg)}  persona={a.persona} "
          f"({len(persona)} chars)", flush=True)

    per_list, t0 = [], time.time()
    picks = []
    for li in range(a.lists):                  # identical RNG sequence to the serial version
        pick = (rng.sample(pos, min(a.n_pos, len(pos))) + rng.sample(neg, min(a.n_neg, len(neg)))
                + rng.sample(bg, min(a.n_bg, len(bg))))
        if score is not None:
            pick.sort(key=lambda r: -score[r["doc_id"]])
        else:
            rng.shuffle(pick)
        picks.append(pick)

    async def run_list(li, pick):
        items = [{"doc_id": r["doc_id"], "title": r["title"], "elig": elig(r),
                  "excerpt": js_graph._requirements_excerpt(r["text"], r["title"], n=a.excerpt_n),
                  "score": (score or {}).get(r["doc_id"], 1.0)} for r in pick]
        tl = time.time()
        if a.mode == "pointwise":
            reranked = await _pointwise([dict(i) for i in items], persona)
        else:
            reranked = await js_graph._rerank_postings([dict(i) for i in items], persona,
                                                       window=a.window, stride=a.stride, iters=a.iters)
        in_order = [i["doc_id"] for i in items]
        llm_order = [i["doc_id"] for i in reranked]
        bl = [dict(i) for i in reranked]
        js_graph._blend_rerank(bl, a.blend_w)
        blend_order = [i["doc_id"] for i in sorted(bl, key=lambda p: -p["score"])]
        rec = {"list": li, "input": metrics(in_order, by_id), "llm": metrics(llm_order, by_id),
               "blend": metrics(blend_order, by_id), "list_secs": round(time.time() - tl, 1),
               "llm_order": llm_order, "input_order": in_order,
               "pw_scores": {i["doc_id"]: i.get("pw_score") for i in reranked} if a.mode == "pointwise" else None}
        print(f"  list {li:2d}: NDCG@12 input {rec['input']['ndcg@12']:.3f} -> llm {rec['llm']['ndcg@12']:.3f} "
              f"-> blend {rec['blend']['ndcg@12']:.3f}   pair_acc {rec['input']['pair_acc']:.2f} -> "
              f"{rec['llm']['pair_acc']:.2f}  ({rec['list_secs']}s)", flush=True)
        return rec

    if a.concurrency > 0:
        per_list = list(await asyncio.gather(*[run_list(li, p) for li, p in enumerate(picks)]))
    else:
        for li, p in enumerate(picks):
            per_list.append(await run_list(li, p))

    kinds = [classify(c) for c in CALLS]
    agg = {}
    for cond in ("input", "llm", "blend"):
        agg[cond] = {m: float(np.nanmean([r[cond][m] for r in per_list])) for m in ("ndcg@12", "ndcg@24", "pair_acc")}
        ar = [x for r in per_list for x in r[cond]["apply_ranks"]]
        agg[cond]["mean_rank_apply"] = float(np.mean(ar)) if ar else float("nan")
    res = {
        "tag": a.tag or os.path.basename(a.model.rstrip("/")), "model": a.model, "url": a.url,
        "persona_mode": a.persona, "prompt_file": a.prompt_file, "order_from": a.order_from,
        "mode": a.mode, "excerpt_n": a.excerpt_n, "excerpt_cap": a.excerpt_cap, "concurrency": a.concurrency,
        "structured": a.structured,
        "window": a.window, "stride": a.stride, "iters": a.iters, "seed": a.seed,
        "lists": a.lists, "list_size": a.n_pos + a.n_neg + a.n_bg, "guided_probe": guided,
        "agg": agg,
        "llm_minus_input": {m: agg["llm"][m] - agg["input"][m] for m in ("ndcg@12", "ndcg@24", "pair_acc")},
        "windows": len(CALLS),
        "json_fail_rate": kinds.count("json_fail") / max(1, len(kinds)),
        "partial_rate": kinds.count("partial") / max(1, len(kinds)),
        "transport_error_rate": kinds.count("transport_error") / max(1, len(kinds)),
        "mean_call_secs": float(np.mean([c["secs"] for c in CALLS])) if CALLS else None,
        "wall_secs": round(time.time() - t0, 1),
        "per_list": per_list,
        "p50_call_secs": float(np.median([c["secs"] for c in CALLS])) if CALLS else None,
        "mean_list_secs": float(np.mean([r["list_secs"] for r in per_list])),
        "bad_raw_examples": [c["raw"][:300] for c, k in zip(CALLS, kinds) if k != "ok"][:8],
    }
    os.makedirs(common.RESULTS, exist_ok=True)
    out = os.path.join(common.RESULTS, f"rerank_{res['tag']}_{a.persona}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("tag", "agg", "llm_minus_input", "windows", "json_fail_rate",
                                          "partial_rate", "transport_error_rate", "mean_call_secs", "wall_secs")},
                     indent=1))
    lb = os.path.join(common.RESULTS, "rerank_leaderboard.tsv")
    new = not os.path.exists(lb)
    with open(lb, "a") as L:
        if new:
            L.write("time\ttag\tpersona\tprompt\tndcg12_input\tndcg12_llm\tndcg12_blend\tpair_input\tpair_llm"
                    "\tjson_fail\tpartial\tsecs_per_call\n")
        L.write("\t".join(map(str, [time.strftime("%Y-%m-%d %H:%M"), res["tag"], a.persona, a.prompt_file or "prod",
                                    common.fmt(agg["input"]["ndcg@12"]), common.fmt(agg["llm"]["ndcg@12"]),
                                    common.fmt(agg["blend"]["ndcg@12"]), common.fmt(agg["input"]["pair_acc"]),
                                    common.fmt(agg["llm"]["pair_acc"]), common.fmt(res["json_fail_rate"]),
                                    common.fmt(res["partial_rate"]), common.fmt(res["mean_call_secs"], 1)])) + "\n")
    print(f"-> {out}")


asyncio.run(main())
