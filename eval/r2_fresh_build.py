#!/usr/bin/env python3
"""Round 2 overfit guard: a FRESH sample of gate-kept postings, fetched live from
random curated target boards with the production fetchers (ats_engine) and
gated with production js_graph._posting_gate; excludes every dataset doc_id.
Output: r2/fresh/fresh_rows.json (dataset-row format, ungraded)."""
import asyncio, json, os, random, sys
S = os.environ["LOOP"]
sys.path.insert(0, os.path.join(S, "harness")); sys.path.insert(0, os.path.join(S, "stubs"))
os.environ["JSEVAL_ROOT"] = os.path.join(S, "mirror")
import common
os.environ["JOB_SWARM_DB"] = os.path.join(S, "r2", "fresh", "none.db")
os.environ.setdefault("JOB_SWARM_DATA", os.path.join(S, "r2", "fresh", "data"))
os.environ.setdefault("JOB_SWARM_CONFIG", os.path.join(common.PROD_CODE, "job_swarm_config.json"))
sys.path.insert(0, common.PROD_CODE)
import aiohttp, ats_engine, js_graph

rows = common.load_dataset()
have = {r["doc_id"] for r in rows}
have_url = {r["url"] for r in rows}
tb = json.load(open(os.path.join(common.PROD_CODE, "target_boards.json")))["boards"]
boards = js_graph._load_target_boards(os.path.join(common.PROD_CODE, "target_boards.json"))
cfg = json.load(open(os.environ["JOB_SWARM_CONFIG"]))
terms = [t.lower() for t in cfg.get("ats_title_terms", ats_engine.DEFAULT_TITLE_TERMS)]
rng = random.Random(20260930)
cand = [b for b in tb if b["provider"] in ("greenhouse", "ashby", "lever")]
rng.shuffle(cand)
PER_BOARD, TARGET = 2, int(os.environ.get("TARGET", 70))

async def main():
    out, stats = [], {"boards": 0, "served": 0, "ranked": 0, "gate_keep": 0, "new_keep": 0}
    async with aiohttp.ClientSession() as s:
        for b in cand:
            if len(out) >= TARGET:
                break
            try:
                ps = await ats_engine._FETCHERS[b["provider"]](s, b["slug"]) or []
            except Exception as e:
                print("fail", b["slug"], e); continue
            stats["boards"] += 1; stats["served"] += len(ps)
            ranked = ats_engine.rank_for_cap([p for p in ps if p.get("native_id") and p.get("title")], terms)
            stats["ranked"] += len(ranked)
            meta = {k: b[k] for k in ("lane", "tier") if k in b}
            keep = []
            for p in ranked:
                did = ats_engine._doc_id(b["provider"], p["native_id"])
                gf = ats_engine._ghost_flags(p)
                d = {"doc_id": did, "org_key": b["org_key"], "source": "ats_jobs", "date": p["date"],
                     "title": f"{p['title']} - {p['location'] or 'location n/a'}", "url": p["url"],
                     "text": f"{p['title']}. {p['description']}",
                     "extra": {"provider": b["provider"], "board": b["slug"], "location": p["location"],
                               "salary": p["salary"], "posting": True,
                               "loc_class": ats_engine.location_class(p["location"]), **meta,
                               **({"updated_at": p["updated_at"]} if p.get("updated_at") else {}),
                               **({"ghost_flags": gf} if gf else {})}}
                g = js_graph._posting_gate({"title": d["title"], "extra": dict(d["extra"]), "org_key": d["org_key"],
                                            "source": "ats_jobs"}, d["text"], boards)
                if not g.get("keep"):
                    continue
                stats["gate_keep"] += 1
                if did in have or p["url"] in have_url:
                    continue
                d["gate"] = {k: g.get(k) for k in ("keep", "reason", "program", "tags", "lane", "geo")}
                d["clean"] = common.prod_clean_posting(d["text"])
                keep.append(d)
            stats["new_keep"] += len(keep)
            rng.shuffle(keep)
            out += keep[:PER_BOARD]
            print(f"{b['provider']}/{b['slug']}: served {len(ps)} ranked {len(ranked)} new-keep {len(keep)} -> total {len(out)}", flush=True)
    return out[:TARGET], stats

out, stats = asyncio.run(main())
print(stats)
json.dump({"stats": stats, "rows": out}, open(os.path.join(S, "r2", "fresh", "fresh_rows.json"), "w"), indent=1)
