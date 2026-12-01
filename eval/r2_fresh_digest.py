import json, os, re, sys
S = os.environ["LOOP"]
sys.path.insert(0, os.path.join(S, "harness")); sys.path.insert(0, os.path.join(S, "stubs"))
os.environ["JSEVAL_ROOT"] = os.path.join(S, "mirror")
import common
os.environ["JOB_SWARM_DB"] = os.path.join(S, "r2", "fresh", "none.db")
os.environ.setdefault("JOB_SWARM_DATA", os.path.join(S, "r2", "fresh", "data"))
os.environ.setdefault("JOB_SWARM_CONFIG", os.path.join(common.PROD_CODE, "job_swarm_config.json"))
sys.path.insert(0, common.PROD_CODE)
import ats_engine, js_graph
F = json.load(open(os.path.join(S, "r2", "fresh", "fresh_rows.json")))
rows = F["rows"]
for r in rows: r["set"] = "fresh_board"
have = {r["doc_id"] for r in rows}
tb = {b["org_key"]: b for b in json.load(open(os.path.join(common.PROD_CODE, "target_boards.json")))["boards"]}
boards = js_graph._load_target_boards(os.path.join(common.PROD_CODE, "target_boards.json"))
rep = json.load(open(os.path.join(S, "r2", "fresh", "fresh_pool.json")))
for x in rep:
    if x["doc_id"] in have: continue
    loc = x["title"].rsplit(" - ", 1)[-1] if " - " in x["title"] else None
    b = tb.get(x["org_key"], {})
    ex = {"provider": x.get("provider"), "board": b.get("slug"), "location": loc, "posting": True,
          "loc_class": ats_engine.location_class(loc), **{k: b[k] for k in ("lane", "tier") if k in b}}
    d = {"doc_id": x["doc_id"], "org_key": x["org_key"], "source": "ats_jobs", "title": x["title"], "url": x["url"],
         "text": x["posting_text"], "extra": ex, "set": "fresh_report"}
    g = js_graph._posting_gate({"title": d["title"], "extra": dict(ex), "org_key": d["org_key"], "source": "ats_jobs"}, d["text"], boards)
    d["gate"] = {k: g.get(k) for k in ("keep", "reason", "program", "tags", "lane", "geo")}
    d["clean"] = common.prod_clean_posting(d["text"])
    rows.append(d)
json.dump(rows, open(os.path.join(S, "r2", "fresh", "fresh_all.json"), "w"), indent=1)
KEY = re.compile(r"[^.]*\b(\d+\+?\s*(?:-\s*\d+\s*)?years?|new grad|early[- ]career|entry[- ]level|recent grad|ph\.?d|senior|staff|principal|clearance|lead|manag|intern|wet[- ]lab|travel|on[- ]?site|hybrid|in[- ]office)\b[^.]*\.", re.I)
for i, r in enumerate(rows):
    t = r["clean"]
    hits = []
    for m in KEY.finditer(t):
        s = m.group(0).strip()
        if s not in hits: hits.append(s[:220])
    print(f"### {i} [{r['doc_id'][:10]}] {r['set']} gate={r['gate'].get('keep')} lane={r['gate'].get('lane')} tags={r['gate'].get('tags')}")
    print(f"TITLE: {r['title']} | org {r['org_key']} | loc_class {r['extra'].get('loc_class')}")
    print("HEAD:", t[:350].replace("\n", " "))
    print("KEY:", " || ".join(hits[:9]))
    print()
