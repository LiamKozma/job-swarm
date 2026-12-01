#!/usr/bin/env python3
"""V7: POINTWISE LLM judge on the model the nightly already serves
(Llama-3.3-70B-AWQ). One guided-JSON call per posting (order-free, so no
listwise position bias), returning structured eligibility fields + a 1-5 fit.
Scores every dataset row; writes results/judge_<tag>.json (raw answers,
parse stats, latency). combine_r1.py turns it into ranking variants.

  python3 eval_judge.py --url http://localhost:PORT/v1/chat/completions --model /data/models/... --tag llama33
"""
import argparse
import asyncio
import json
import os
import sys
import time

import aiohttp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--tag", default="llama33")
ap.add_argument("--concurrency", type=int, default=16)
ap.add_argument("--chars", type=int, default=6000)
ap.add_argument("--persona", default="prod", choices=["prod", "resume"])
a = ap.parse_args()

os.environ.setdefault("JOB_SWARM_DB", os.path.join(common.ROOT, "db", "job_swarm.snap.db"))
os.environ.setdefault("JOB_SWARM_DATA", os.path.join(common.ROOT, "scratch_data"))
os.environ.setdefault("JOB_SWARM_REPORTS", os.path.join(common.ROOT, "scratch_reports"))
os.environ["JOB_SWARM_PROFILE_DIR"] = common.PROFILE_DIR
if a.persona == "resume":
    os.environ["JOB_SWARM_RESUME_TEX"] = common.RESUME_TEX
else:
    os.environ.pop("JOB_SWARM_RESUME_TEX", None)
sys.path.insert(0, common.PROD_CODE)
import js_graph  # noqa: E402

LANES = ["forward_deployed", "applied_ai_ml", "research_engineer", "ml_infra_inference_gpu",
         "llm_eval_agents", "ml_data_science", "other_software", "non_engineering"]
SCHEMA = {
    "type": "object",
    "properties": {
        "requirements_summary": {"type": "string", "maxLength": 300},
        "location_us": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "level": {"type": "string", "enum": ["intern", "new_grad", "early_career", "mid", "senior_or_above"]},
        "min_years_required": {"type": "integer", "minimum": 0, "maximum": 20},
        "phd_required": {"type": "boolean"},
        "bench_wet_lab": {"type": "boolean"},
        "fellowship_or_contract": {"type": "boolean"},
        "lane": {"type": "string", "enum": LANES},
        "fit": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["requirements_summary", "location_us", "level", "min_years_required", "phd_required",
                 "bench_wet_lab", "fellowship_or_contract", "lane", "fit"],
}
SYSTEM = (
    "You screen ONE job posting for ONE early-career candidate and decide how worth applying it is. "
    "First read the posting's requirements; then fill the eligibility fields from what the posting "
    "actually says (years of experience: the minimum number stated for the role, 0 if none; level: from "
    "title and requirements; location_us: yes if a US location or US-remote is offered).\n"
    "Then give fit on this scale:\n"
    "5 = apply today: US/US-remote, new-grad or early-career (<=2 years or none stated), in one of his "
    "TOP lanes, and the core of the role is work he has shipped.\n"
    "4 = strong: top-lane role he is eligible for with one small gap (e.g. asks 3 years, or one missing "
    "tool).\n"
    "3 = stretch: adjacent lane or a real gap (asks 3-4 years, PhD preferred, heavy Kubernetes/C++ core), "
    "still winnable.\n"
    "2 = poor: mostly outside his lanes, or clearly above his level (senior/staff/lead, 5+ years).\n"
    "1 = no: ineligible (non-US only, bench/wet-lab, PhD required, internship/fellowship only, sales/"
    "recruiting, manager).\n"
    "GPU/CUDA work, LLM serving, LLM evals and agent harnesses are STRENGTHS. Topic overlap alone is not "
    "fit: a senior role in his exact topic is a 2. Never reward company prestige or boilerplate.\n"
    "Output ONLY this JSON object, no prose, no code fence, exactly these keys:\n"
    '{"requirements_summary": "<=300 chars", "location_us": "yes|no|unclear", '
    '"level": "intern|new_grad|early_career|mid|senior_or_above", "min_years_required": <int>, '
    '"phd_required": <bool>, "bench_wet_lab": <bool>, "fellowship_or_contract": <bool>, '
    '"lane": "' + "|".join(LANES) + '", "fit": <1-5>}'
)


def user_prompt(r, persona):
    ex = r["extra"] or {}
    g = r.get("gate") or {}
    hdr = " · ".join(x for x in (ex.get("location"), f"{int(r.get('days_open') or 0)}d open",
                                 (g.get("tags") or [None])[0]) if x)
    return (f"CANDIDATE PROFILE:\n{persona}\n\nPOSTING: {r['title']}\n[{hdr}]\n"
            f"{r['clean'][:a.chars]}")


async def one(session, sem, r, persona):
    body = {"model": a.model, "temperature": 0.0, "max_tokens": 400,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user_prompt(r, persona)}],
            # vLLM 0.22 silently IGNORES the legacy guided_json field (round-1
            # finding: 255/255 answers came back free-form); response_format
            # json_schema is the supported structured-output path.
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "posting_judge", "schema": SCHEMA}}}
    async with sem:
        t = time.time()
        for attempt in range(3):
            try:
                async with session.post(a.url, json=body) as resp:
                    d = await resp.json()
                raw = d["choices"][0]["message"]["content"]
                usage = d.get("usage") or {}
                break
            except Exception as e:  # noqa: BLE001
                raw, usage = f"ERROR {e!r}", {}
                await asyncio.sleep(2)
        dt = time.time() - t
    obj = js_graph._extract_json(raw) if not raw.startswith("ERROR") else None
    if isinstance(obj, dict) and "fit" in obj and not all(k in obj for k in SCHEMA["required"]):
        obj = {**{k: None for k in SCHEMA["required"]}, **obj, "_partial": True}
    ok = isinstance(obj, dict) and all(k in obj for k in SCHEMA["required"])
    return {"doc_id": r["doc_id"], "raw": raw[:1200], "ok": ok, "obj": obj if ok else None, "secs": round(dt, 2),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}


async def main():
    rows = common.load_dataset()
    persona = js_graph._candidate_persona(None)
    sem = asyncio.Semaphore(a.concurrency)
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
        out = await asyncio.gather(*[one(s, sem, r, persona) for r in rows])
    wall = time.time() - t0
    nok = sum(o["ok"] for o in out)
    res = {"tag": a.tag, "model": a.model, "persona": a.persona, "n": len(out), "n_ok": nok,
           "parse_fail_rate": 1 - nok / len(out), "wall_s": round(wall, 1), "concurrency": a.concurrency,
           "secs_per_100_postings": round(100 * wall / len(out), 1),
           "mean_prompt_tokens": float(np.mean([o["prompt_tokens"] or 0 for o in out])),
           "mean_completion_tokens": float(np.mean([o["completion_tokens"] or 0 for o in out])),
           "items": out}
    json.dump(res, open(os.path.join(common.RESULTS, f"judge_{a.tag}_{a.persona}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=1))
    from collections import Counter
    print("fit distribution", Counter((o["obj"] or {}).get("fit") for o in out))
    print("partial", sum(1 for o in out if (o["obj"] or {}).get("_partial")), "sample raw:", [o["raw"][:300] for o in out[:2]])


asyncio.run(main())
