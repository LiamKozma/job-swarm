#!/usr/bin/env python3
"""Fidelity test of loop/embed_patch.diff: import the PATCHED trajectory_engine /
profile_engine (harness/patched/, other modules from prod_code/), build the fit
vectors exactly as profile_engine does, score the dataset's stored V0 posting
vectors through alignment_score(posting=True) + apply_neg_penalty on the gated
slate, and cross_rerank the gated head; compare with the harness variants."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common
os.environ["JOB_SWARM_RESUME_TEX"] = common.RESUME_TEX
os.environ["JOB_SWARM_XRERANK_MODEL"] = "/scratch/lmk04992/jseval/embed/models/Qwen3-Reranker-4B"
sys.path.insert(0, common.PROD_CODE)
sys.path.insert(0, os.path.join(HERE, "patched"))
import trajectory_engine as te, profile_engine as pe
import eval_embed
print("patched te from", te.__file__, "scheme", te.EMBED_SCHEME, "mode", te.FIT_MODE)
rows = common.load_dataset(); ids = [r["doc_id"] for r in rows]
d0 = eval_embed.doc_embeddings(eval_embed.resolve("V0"), rows)
res_txt = pe._resume_text()
print("resume chars", len(res_txt), res_txt[:120])
vec = te.embed_query(res_txt)
lanes = te.embed_query(pe.TARGET_LANES, "Given a description of a target role, retrieve job postings for that role")
negs = te.encode_docs(pe.NEG_PROTOTYPES)
te.set_fit_vectors(lanes, negs)
gk = [r for r in rows if (r.get("gate") or {}).get("keep")]
slate = [{"doc_id": r["doc_id"], "embedding": d0[r["doc_id"]]} for r in rows]
for p in slate:
    p["align"] = te.alignment_score(p["embedding"], vec, None, posting=True)
# penalty: production median is over the gated slate -> compute tau there, apply to all
gslate = [p for p in slate if p["doc_id"] in {r["doc_id"] for r in gk}]
te.apply_neg_penalty(gslate)
tau = float(np.median([p["neg_sim"] for p in gslate]))
for p in slate:
    if p not in gslate:
        ns = te.neg_similarity(p["embedding"]); p["align"] -= te.NEG_LAMBDA * max(0.0, ns - tau)
sc = {p["doc_id"]: p["align"] for p in slate}
ref = json.load(open(os.path.join(common.RESULTS, "embed_R1_V5V1.json")))["scores"]
from itertools import combinations
a = np.array([sc[d] for d in ids]); b = np.array([ref[d] for d in ids])
ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
print("spearman patched-vs-harness V5V1", float(np.corrcoef(ra, rb)[0, 1]))
m = common.score_all(rows, sc)
print("\n".join(common.summary_lines("PATCH_V5V1", "patched code path", m)))
json.dump({"variant": "PATCH_V5V1", "desc": "patched code path", "spec": {}, **m,
           "scores": {d: round(float(s), 6) for d, s in sc.items()}},
          open(os.path.join(common.RESULTS, "embed_PATCH_V5V1.json"), "w"))
# V6 through the patched code (release + reranker), over the gated rows + graded, top 100 of the whole set
texts = {r["doc_id"]: r["text"] for r in rows}
import torch
torch.cuda.reset_peak_memory_stats(); t = time.time()
q = ("M.S. Statistics (UGA, 2026). GPU and LLM systems engineer")  # placeholder replaced below
import js_graph
q = js_graph._candidate_persona(None).split("\n", 1)[0][:1600]
os.environ.pop("JOB_SWARM_RESUME_TEX", None)
ok = te.cross_rerank(slate, texts, q)
print("cross_rerank ok", ok, "secs", round(time.time() - t, 1), "peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
sc2 = {p["doc_id"]: p["align"] for p in slate}
m2 = common.score_all(rows, sc2)
print("\n".join(common.summary_lines("PATCH_V6", "patched cross_rerank over V5V1, top-100", m2)))
json.dump({"variant": "PATCH_V6", "desc": "patched cross_rerank (prod persona query) top-100 over V5V1", "spec": {}, **m2,
           "scores": {d: round(float(s), 6) for d, s in sc2.items()}},
          open(os.path.join(common.RESULTS, "embed_PATCH_V6.json"), "w"))
ps = eval_embed.prodscore(rows, sc2)
m3 = common.score_all(rows, ps)
print("\n".join(common.summary_lines("PATCH_V6_ps", "x prod multipliers", m3)))
json.dump({"variant": "PATCH_V6_ps", "desc": "PATCH_V6 x prod multipliers", "spec": {}, **m3,
           "scores": {d: round(float(s), 6) for d, s in ps.items()}},
          open(os.path.join(common.RESULTS, "embed_PATCH_V6_ps.json"), "w"))
ps1 = eval_embed.prodscore(rows, sc)
json.dump({"variant": "PATCH_V5V1_ps", "desc": "", "spec": {}, **common.score_all(rows, ps1),
           "scores": {d: round(float(s), 6) for d, s in ps1.items()}},
          open(os.path.join(common.RESULTS, "embed_PATCH_V5V1_ps.json"), "w"))
