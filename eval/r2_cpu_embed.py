#!/usr/bin/env python3
"""Round 2 (CPU, sapelo2 unreachable): Qwen3-Embedding-8B via transformers,
last-token pooling (= sentence-transformers config of the model), fp32.
1. fidelity: re-embed 4 dataset postings (512 cap) vs stored prod vectors,
   and the 4 round-1 negative prototypes vs r1 QN;
2. embed the 96 fresh postings (production path: clean[:6000], no prompt, 512 cap);
3. embed candidate 5th/6th negative prototypes.
Writes r2/fresh/fresh_emb.npz and r2/cpu_embed_log.json."""
import json, os, sys, time
import numpy as np
S = os.environ["LOOP"]
sys.path.insert(0, os.path.join(S, "harness")); os.environ["JSEVAL_ROOT"] = os.path.join(S, "mirror")
import common
import torch
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(int(os.environ.get("THREADS", "6")))
M = os.path.join(S, "models", "Qwen3-Embedding-8B")
tok = AutoTokenizer.from_pretrained(M, padding_side="left")
t0 = time.time()
model = AutoModel.from_pretrained(M, torch_dtype=torch.float32, low_cpu_mem_usage=True).eval()
LOG = {"load_s": round(time.time() - t0, 1)}
print("loaded", LOG, flush=True)

def enc(texts, max_len=512, prompt=None):
    out = []
    with torch.no_grad():
        for t in texts:
            x = tok([(prompt or "") + t], truncation=True, max_length=max_len, return_tensors="pt")
            h = model(**x).last_hidden_state[:, -1, :]
            out.append(torch.nn.functional.normalize(h.float(), dim=-1)[0].numpy())
    return np.stack(out).astype(np.float32)

rows = common.load_dataset(); ids = [r["doc_id"] for r in rows]
E = np.load(os.path.join(common.DATA, "prod_emb.npy")).astype(np.float32)
eid = json.load(open(os.path.join(common.DATA, "prod_emb_ids.json"))); pos = {d: i for i, d in enumerate(eid)}
raw = np.load(os.path.join(common.RESULTS, "r1_raw.npz"))
chk = [rows[i] for i in (0, 60, 120, 200)]
t = time.time(); V = enc([r["clean"] for r in chk])
LOG["fid_s_per_posting"] = round((time.time() - t) / len(chk), 1)
LOG["fid_posting_cos"] = [float(v @ (E[pos[r["doc_id"]]] / np.linalg.norm(E[pos[r["doc_id"]]]))) for v, r in zip(V, chk)]
src = open(os.path.join(S, "harness", "eval_r1.py")).read()
ns = {}
exec(src[src.index("NEGS = ["):src.index("# ----", src.index("NEGS = ["))], ns)
QN = enc(ns["NEGS"])
LOG["fid_QN_cos"] = [float(a @ b) for a, b in zip(QN, raw["QN"])]
print(json.dumps(LOG), flush=True)

NEW_NEGS = {
    "phd_research_scientist": "Research Scientist, PhD required. Leads an independent research agenda with a first-author publication record at NeurIPS, ICML or ICLR; PhD in machine learning or a related field plus postdoctoral or industry research experience; sets research direction.",
    "hardware_embedded": "Hardware / Embedded / Electrical Engineer. Firmware, FPGA and ASIC design, PCB layout, signal and power integrity, lab bring-up, mechanical and systems engineering for physical products.",
}
QX = enc(list(NEW_NEGS.values()))
fresh = json.load(open(os.path.join(S, "r2", "fresh", "fresh_all.json")))
t = time.time(); F = enc([r["clean"] for r in fresh])
LOG["fresh_n"] = len(fresh); LOG["fresh_s_per_posting"] = round((time.time() - t) / len(fresh), 1)
np.savez(os.path.join(S, "r2", "fresh", "fresh_emb.npz"), ids=np.array([r["doc_id"] for r in fresh]), F=F,
         QN_cpu=QN, QX=QX, QX_names=np.array(list(NEW_NEGS)))
json.dump(LOG, open(os.path.join(S, "r2", "cpu_embed_log.json"), "w"), indent=1)
print(json.dumps(LOG), flush=True)
