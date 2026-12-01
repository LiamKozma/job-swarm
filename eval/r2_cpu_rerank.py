#!/usr/bin/env python3
"""Round 2 (CPU): Qwen3-Reranker-4B p(yes) with a chosen query / instruction
over a chosen row set. Same prompt template, 2048-token doc cap and 3072 cap
as eval_r1.py / the patched cross_rerank. fp32, batch 1 (no padding), and the
constant <system+Instruct+Query> prefix KV is computed once and reused.
  --rows primary|fresh|check16   --query summary_skills|persona|resume_line   --instr base|strong
Writes r2/rr_<rows>_<query>_<instr>.json {doc_id: p_yes} (incremental, resumable)."""
import argparse, copy, json, os, re, sys, time
import numpy as np
S = os.environ["LOOP"]
sys.path.insert(0, os.path.join(S, "harness")); sys.path.insert(0, os.path.join(S, "stubs"))
os.environ["JSEVAL_ROOT"] = os.path.join(S, "mirror")
import common
ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="primary"); ap.add_argument("--query", default="summary_skills")
ap.add_argument("--instr", default="base"); ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()

tex = open(common.RESUME_TEX).read(); body = tex.split("\\begin{document}", 1)[-1]
SUMMARY = common.tex_plain(re.search(r"\\section\{Summary\}(.*?)\\section", body, re.S).group(1))
SKILLS = [f"{common.tex_plain(x)}: {common.tex_plain(y)}" for x, y in re.findall(r"\\skills\{([^}]*)\}\{([^}]*)\}", body)]
os.environ.setdefault("JOB_SWARM_DB", os.path.join(S, "r2", "fresh", "none.db"))
os.environ.setdefault("JOB_SWARM_DATA", os.path.join(S, "r2", "fresh", "data"))
sys.path.insert(0, common.PROD_CODE)
import js_graph
Q = {"summary_skills": f"{SUMMARY} " + " ".join(SKILLS),                       # round-1 eval query
     "persona": js_graph.CANDIDATE_PERSONA.split("\n", 1)[0][:1600],             # what sapelo2 passes today (no resume.tex there)
     "resume_line": ("From the current resume: " + js_graph._persona_from_tex(common.RESUME_TEX))[:1600]}  # after resume.tex is deployed
BASE = ("Given an early-career candidate's resume (MS Statistics 2026, 0-2 years), judge whether he should "
        "apply to this job posting. Answer yes only if ALL hold: the role is in the United States or "
        "US-remote; it is entry-level or early-career (not senior, staff, principal, lead or manager, and "
        "does not require 5+ years); it is not wet-lab or bench work; it is not a fellowship, internship, "
        "sales or recruiting role; and it is in one of his lanes: forward-deployed or solutions "
        "engineering, applied AI/ML engineering, research engineering, ML infrastructure / inference / "
        "GPU performance, LLM evaluation or agents, or ML data science.")
STRONG = BASE.replace(
    "(not senior, staff, principal, lead or manager, and does not require 5+ years)",
    "(not senior, staff, principal, lead, manager or head; does not require 5 or more years of professional "
    "experience; does not require a PhD or a first-author publication record; and does not ask him to set "
    "research direction or lead a team. Asking for 1-4 years is acceptable)")
assert STRONG != BASE
INSTR = {"base": BASE, "strong": STRONG}[a.instr]

rows = common.load_dataset()
if a.rows == "primary":
    R = common.pools(rows)[common.PRIMARY_POOL]
elif a.rows == "check16":
    R = common.pools(rows)[common.PRIMARY_POOL][:16]
else:
    R = json.load(open(os.path.join(S, "r2", "fresh", "fresh_all.json")))
out_fp = os.path.join(S, "r2", f"rr_{a.rows}_{a.query}_{a.instr}.json")
done = json.load(open(out_fp)) if os.path.exists(out_fp) else {}

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(a.threads)
M = os.path.join(S, "models", "Qwen3-Reranker-4B")
tok = AutoTokenizer.from_pretrained(M)
rm = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float32, low_cpu_mem_usage=True).eval()
yes_id, no_id = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
pre = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
       "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
suf = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
prefix = f"{pre}<Instruct>: {INSTR}\n<Query>: {Q[a.query]}\n<Document>: "
pids = tok(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"]
with torch.no_grad():
    pkv = rm(input_ids=pids, use_cache=True).past_key_values
print(f"rows={len(R)} done={len(done)} prefix_tokens={pids.shape[1]} query={a.query} instr={a.instr}", flush=True)
t0 = time.time(); n = 0
for r in R:
    if r["doc_id"] in done:
        continue
    d = tok.decode(tok(r["clean"], add_special_tokens=False)["input_ids"][:2048])
    full = tok(prefix + d + suf, add_special_tokens=False)["input_ids"][:3072]
    # the prefix tokenises identically inside the full string (checked below); reuse its KV
    if full[:pids.shape[1]] == pids[0].tolist():
        rest = torch.tensor([full[pids.shape[1]:]])
        kv = copy.deepcopy(pkv)
        with torch.no_grad():
            lg = rm(input_ids=rest, past_key_values=kv, use_cache=True).logits[:, -1, :]
    else:
        with torch.no_grad():
            lg = rm(input_ids=torch.tensor([full])).logits[:, -1, :]
    two = torch.stack([lg[:, no_id], lg[:, yes_id]], 1).float()
    done[r["doc_id"]] = float(torch.softmax(two, 1)[0, 1])
    n += 1
    if n % 8 == 0:
        json.dump(done, open(out_fp, "w"))
        print(f"  {len(done)}/{len(R)}  {(time.time()-t0)/n:.1f}s/pair", flush=True)
json.dump(done, open(out_fp, "w"))
print(f"DONE {len(done)} pairs, {(time.time()-t0)/max(n,1):.1f}s/pair", flush=True)
