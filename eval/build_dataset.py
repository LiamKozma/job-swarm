#!/usr/bin/env python3
"""Pack the eval dataset (JSONL) from a SNAPSHOT copy of the swarm DB.

Rows (data/dataset.jsonl), one per posting:
  set        graded | recall | background
  grade      apply | stretch | reject (graded), 'recall-<fit>' (recall), None (background)
  reason     graded reject reason (geography/bench/seniority/wrong-field/contract/fellowship/duplicate)
  gain       2 = apply or recall 'strong'; 1 = stretch or recall good/stretch; 0 = reject / background
  text       docs.text as stored;  clean = exact string production embeds
  extra      docs.extra (location, ghost flags, provider...);  days_open as swarm_db computes it
  gate       production _posting_gate verdict (from prod_code/js_graph.py), or null if import failed
Side files: data/prod_emb.npy + data/prod_emb_ids.json (the embedding production STORED
for each row - used by variant V0_stored and as an exactness check on V0).

Background = random sample (seed below) of LIVE ats_jobs postings (seen within 36h of the
snapshot's newest ats_jobs fetch, embedded, not already labeled). ASSUMPTION: background is
unlabeled and treated as irrelevant; bg_grades.json (optional hand grades) measures how
wrong that is.

Usage (inside agent_env.sif, from jseval/harness):
  python3 build_dataset.py --db ../db/job_swarm.snap.db [--n-bg 150] [--seed 20260929]
"""
import argparse
import json
import os
import random
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=os.path.join(common.ROOT, "db", "job_swarm.snap.db"))
ap.add_argument("--n-bg", type=int, default=150)
ap.add_argument("--seed", type=int, default=20260929)
ap.add_argument("--out", default=os.path.join(common.DATA, "dataset.jsonl"))
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
grades = json.load(open(os.path.join(HERE, "inputs", "grades.json")))
recall = json.load(open(os.path.join(HERE, "inputs", "recall.json")))
bg_grades_path = os.path.join(HERE, "inputs", "bg_grades.json")
bg_grades = json.load(open(bg_grades_path)) if os.path.exists(bg_grades_path) else {}

conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
conn.row_factory = sqlite3.Row
NOW_SQL = "(SELECT MAX(COALESCE(last_seen_at, added_at)) FROM docs WHERE source='ats_jobs')"
snap_now = conn.execute(f"SELECT {NOW_SQL}").fetchone()[0]
COLS = (f"doc_id, org_key, source, date, title, url, text, extra, embedding, added_at, last_seen_at, "
        f"round(julianday({NOW_SQL}) - COALESCE(julianday(date), julianday(added_at)), 1) AS days_open")


def fetch(where, params=()):
    return conn.execute(f"SELECT {COLS} FROM docs WHERE {where}", params).fetchall()


rows, embs = [], {}


def add(r, **kw):
    d = {k: r[k] for k in ("doc_id", "org_key", "source", "date", "title", "url", "added_at", "last_seen_at")}
    d["text"] = r["text"] or ""
    d["clean"] = common.prod_clean_posting(d["text"])
    d["extra"] = json.loads(r["extra"] or "{}")
    d["days_open"] = max(0.0, float(r["days_open"] or 0.0))
    d.update(kw)
    rows.append(d)
    if r["embedding"]:
        embs[d["doc_id"]] = np.frombuffer(r["embedding"], dtype=np.float32)


# ---- graded (hand labels vs resume) ----
seen = set()
for pfx, g in grades.items():
    hit = fetch("doc_id LIKE ?", (pfx + "%",))
    if len(hit) != 1:
        print(f"WARN graded {pfx}: {len(hit)} matches")
        continue
    gain = {"apply": 2, "stretch": 1}.get(g["grade"], 0)
    add(hit[0], set="graded", grade=g["grade"], reason=g["reason"] or None, note=g.get("note"), gain=gain)
    seen.add(hit[0]["doc_id"])

# ---- recall (web-found good fits that are in the DB; US only; graded wins) ----
for rc in recall:
    if not rc.get("doc_id") or rc.get("non_us") or rc["doc_id"] in seen:
        continue
    hit = fetch("doc_id = ?", (rc["doc_id"],))
    if not hit:
        continue
    gain = 2 if rc["fit"] == "strong" else 1
    add(hit[0], set="recall", grade=f"recall-{rc['fit']}", reason=None, note=rc["why"][:300], gain=gain)
    seen.add(rc["doc_id"])

# ---- background (random live ats_jobs) ----
cand = [r[0] for r in conn.execute(
    f"SELECT doc_id FROM docs WHERE source='ats_jobs' AND embedding IS NOT NULL "
    f"AND COALESCE(last_seen_at, added_at) >= datetime({NOW_SQL}, '-36 hours') ORDER BY doc_id")]
cand = [c for c in cand if c not in seen]
rng = random.Random(args.seed)
pick = rng.sample(cand, min(args.n_bg, len(cand)))
for did in pick:
    r = fetch("doc_id = ?", (did,))[0]
    add(r, set="background", grade=None, reason=None, note=None, gain=0,
        bg_grade=(bg_grades.get(did[:10]) or {}).get("grade"))

# ---- production gate verdict (import the deployed code COPY) ----
os.environ.setdefault("JOB_SWARM_DB", args.db)             # never the live DB
os.environ.setdefault("JOB_SWARM_DATA", os.path.join(common.ROOT, "scratch_data"))
os.environ.setdefault("JOB_SWARM_REPORTS", os.path.join(common.ROOT, "scratch_reports"))
os.environ.setdefault("JOB_SWARM_CONFIG", os.path.join(common.PROD_CODE, "job_swarm_config.json"))
sys.path.insert(0, common.PROD_CODE)
try:
    import js_graph
    boards = js_graph._load_target_boards(os.path.join(common.PROD_CODE, "target_boards.json"))
    for d in rows:
        p = {"title": d["title"], "extra": dict(d["extra"]), "org_key": d["org_key"], "source": d["source"]}
        g = js_graph._posting_gate(p, d["text"], boards)
        d["gate"] = {k: g[k] for k in ("keep", "reason", "program", "tags", "lane", "geo")}
    print("gates: computed with prod_code/js_graph._posting_gate")
except Exception as e:  # noqa: BLE001
    print(f"WARN gate import failed ({e!r}); gate=null")
    for d in rows:
        d["gate"] = None

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w") as f:
    for d in rows:
        f.write(json.dumps(d) + "\n")
ids = [d["doc_id"] for d in rows if d["doc_id"] in embs]
np.save(os.path.join(common.DATA, "prod_emb.npy"), np.stack([embs[i] for i in ids]).astype(np.float32))
json.dump(ids, open(os.path.join(common.DATA, "prod_emb_ids.json"), "w"))
meta = {"snapshot_now": snap_now, "db": args.db, "seed": args.seed, "n_bg_candidates": len(cand),
        "counts": {s: sum(1 for d in rows if d["set"] == s) for s in ("graded", "recall", "background")},
        "n_with_prod_emb": len(ids),
        "gate_keep_background": sum(1 for d in rows if d["set"] == "background" and (d["gate"] or {}).get("keep"))}
json.dump(meta, open(os.path.join(common.DATA, "dataset_meta.json"), "w"), indent=1)
print(json.dumps(meta, indent=1))
