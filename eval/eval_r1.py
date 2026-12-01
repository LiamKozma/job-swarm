#!/usr/bin/env python3
"""Loop round 1 (embedding): V5+V1 lanes/resume/negative-prototype profile,
V3 section1024 postings, ingest clip 12000, V6 Qwen3-Reranker-4B fusion.

One GPU, one embedder load (bf16, left padding = the embed_v2 patch), then the
embedder is released and the 4B reranker loaded (= the production plan: the
reranker only fits in the co-tenant slack after release_model()).

Writes results/embed_R1_<name>.json in the eval_embed.py format (so
rescore.py --vs V0 works), plus results/r1_resources.json (VRAM peaks,
timings per 1k postings) and results/r1_raw.npz (all vectors/scores for the
combine step).
"""
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import eval_embed  # noqa: E402

T0 = time.time()
RES = {"gpu": None, "vram_gib": {}, "secs": {}, "per_1k_s": {}, "notes": {}}


def log(*a):
    print(*a, flush=True)


rows = common.load_dataset()
ids = [r["doc_id"] for r in rows]
N = len(rows)
FULL = json.load(open(os.path.join(common.HERE, "inputs", "fulltext_r1.json")))   # doc_id -> un-clipped text
log(f"rows {N}; recovered full text for {len(FULL)} capped rows")

# ---------------------------------------------------------------- texts
# section_text: VERBATIM from loop/patches/embed_v2 trajectory_engine.py
_REQ_RE = re.compile(
    r"\b(minimum qualifications|basic qualifications|required qualifications|"
    r"qualifications|requirements|what you'?ll need|what we'?re looking for|"
    r"what you bring|you have|about you|who you are|must[- ]haves?|"
    r"you should have|you may be a good fit|you might be a fit)\b", re.I)
_RESP_RE = re.compile(
    r"\b(responsibilities|what you'?ll do|what you will do|what you'?ll be doing|"
    r"the role|in this role|your role|about the role|the opportunity|you will)\b", re.I)
_TAIL_RE = re.compile(
    r"(equal (?:employment )?opportunity|\bEEO\b|benefits include|our benefits|"
    r"what we offer|\bperks\b|compensation (?:range|package)|pay range|salary range|"
    r"base salary|pay transparency|reasonable accommodation|E-Verify|"
    r"privacy (?:notice|policy)|applicant privacy)", re.I)


def section_text(text):
    t = common.prod_clean_posting(text, 0).strip()
    lead = t.split(". ", 1)[0][:160]
    lo = min(200, len(t) // 20)
    starts = [m.start() for m in _RESP_RE.finditer(t) if m.start() >= lo][:1] + \
             [m.start() for m in _REQ_RE.finditer(t) if m.start() >= lo][:1]
    s = min(starts) if starts else 0
    if s > 0.8 * len(t):
        s = 0
    body = t[s:]
    m = _TAIL_RE.search(body, 300) if len(body) > 300 else None
    if m:
        body = body[:m.start()]
    return body if s == 0 else f"{lead}. {body}"


def full12k(r):
    return FULL.get(r["doc_id"], r["text"])[:12000 + 200]   # title lead + 12000-char description


tex = open(common.RESUME_TEX).read()
body_tex = tex.split("\\begin{document}", 1)[-1]
RESUME = common.resume_plain()
SUMMARY = common.tex_plain(re.search(r"\\section\{Summary\}(.*?)\\section", body_tex, re.S).group(1))
SKILLS = [f"{common.tex_plain(a)}: {common.tex_plain(b)}" for a, b in re.findall(r"\\skills\{([^}]*)\}\{([^}]*)\}", body_tex)]

I_RESUME = ("Given a candidate's resume, retrieve job postings for roles the candidate "
            "is qualified for and would be a strong early-career fit for")
I_LANE = "Given a description of a target role, retrieve job postings for that role"
LANES = [
    "Forward Deployed Engineer / Solutions Engineer at an AI company. Works directly with customers to deploy LLM and agent systems into production: Python, APIs and integrations, prompt and retrieval pipelines, evaluation, debugging customer workflows end to end. New graduates and early-career engineers welcome.",
    "Applied AI / Machine Learning Engineer. Builds LLM-powered product features: fine-tuning and prompting, retrieval-augmented generation, structured output, evaluation harnesses, model serving, Python and PyTorch. Entry-level or 0-3 years of experience; MS in a quantitative field.",
    "Research Engineer (early career). Implements and scales ML experiments with researchers: PyTorch training and evaluation code, data pipelines, GPU clusters (SLURM, A100/H100), reproducibility, statistics. BS/MS; strong engineering over publications.",
    "ML Infrastructure / Inference / GPU Performance Engineer. LLM serving with vLLM, TensorRT-LLM or Triton, batching and KV cache, CUDA and GPU kernels, CuPy/Numba, profiling and throughput, HPC job orchestration. New grad or early career.",
    "LLM Evaluation / Agents Engineer. Builds evaluation suites, LLM-as-judge calibration, benchmarks, agent harnesses and tool use, reliability and regression gates for language models; Python, statistics. Early-career friendly.",
    "Machine Learning Data Scientist. Statistical modeling, Bayesian inference, experimentation and causal analysis, time-series and state-space models, Python/R/SQL, shipping models to production. MS Statistics, 0-3 years of experience.",
]
NEGS = [
    "Research Associate / Scientist, wet lab. Performs bench experiments: cell culture, assays, PCR, protein purification, fermentation and bioprocess development, maintains laboratory equipment and follows SOPs in the lab.",
    "Senior Staff / Principal Engineer or Engineering Manager. 8+ years of experience, leads and manages teams, owns architecture and roadmap, hires and mentors engineers, director-level stakeholder management.",
    "Account Executive / Sales / Recruiter / Customer Success Manager. Quota-carrying sales, pipeline generation, talent acquisition and recruiting, account management, CRM, negotiation.",
    "Frontend / Mobile / Web Developer or Product Designer. React, TypeScript, CSS, iOS/Android apps, UI/UX design, Figma, marketing websites and SEO.",
]

# ---------------------------------------------------------------- V0 pieces (no GPU: cache + prod profile copies)
v0 = eval_embed.resolve("V0")
d0 = eval_embed.doc_embeddings(v0, rows)          # hits results/cache (fp16, 512, raw text[:6000])
P0 = np.stack([d0[d] for d in ids]).astype(np.float32)
P0 /= np.linalg.norm(P0, axis=1, keepdims=True)
pvec = np.load(os.path.join(common.PROFILE_CACHE, "profile.npy"))
pfac = np.load(os.path.join(common.PROFILE_CACHE, "profile_facets.npy"))
eval_embed._models.clear()

# ---------------------------------------------------------------- embedder (bf16, left pad)
import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

RES["gpu"] = torch.cuda.get_device_name(0)
torch.cuda.reset_peak_memory_stats()
model = SentenceTransformer("Qwen/Qwen3-Embedding-8B", device="cuda",
                            model_kwargs={"torch_dtype": torch.bfloat16},
                            tokenizer_kwargs={"padding_side": "left"})
RES["vram_gib"]["embed_weights"] = round(torch.cuda.memory_allocated() / 2**30, 2)
tok = model.tokenizer
log(f"embedder loaded on {RES['gpu']}: {RES['vram_gib']['embed_weights']} GiB")


def enc(texts, max_len, prompt=None, tpb=8192, tag=None):
    model.max_seq_length = max_len
    bs = max(1, tpb // max_len)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    v = model.encode(texts, batch_size=bs, prompt=prompt, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    torch.cuda.synchronize()
    dt = time.time() - t
    if tag:
        RES["vram_gib"][tag] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        RES["secs"][tag] = round(dt, 2)
        RES["per_1k_s"][tag] = round(1000 * dt / len(texts), 1)
        ntok = np.mean([min(len(tok(x, add_special_tokens=False)["input_ids"]), max_len) for x in texts])
        RES["notes"][tag] = f"n={len(texts)} cap={max_len} bs={bs} mean_tok={ntok:.0f}"
        log(f"  {tag}: {RES['notes'][tag]} peak {RES['vram_gib'][tag]} GiB  {dt:.1f}s ({RES['per_1k_s'][tag]} s/1k)")
    return v


def qp(i):
    return f"Instruct: {i}\nQuery:"


# warm-up (first encode includes CUDA init/kernels)
enc(["warm up " * 50] * 16, 512)
clean6k = [r["clean"] for r in rows]
# timing reference in the SAME process/GPU: the production posting path (512 cap, 16/batch)
P0b = enc(clean6k, 512, tpb=16 * 512, tag="P0_trunc512_bs16_bf16")
sec6k = [section_text(r["text"]) for r in rows]
sec12k = [section_text(full12k(r)) for r in rows]
P3 = enc(sec6k, 1024, tag="P3_section1024_tpb8192")
P3x = enc(sec12k, 1024, tag="P3x_section1024_clip12k")
# clip 12000 under the CURRENT scheme (trunc512): only the 50 recovered rows can change
chg = [i for i, r in enumerate(rows) if r["doc_id"] in FULL]
P0x_sub = enc([common.prod_clean_posting(full12k(rows[i]), 12200) for i in chg], 512, tpb=16 * 512)
RES["notes"]["clip12k_under_trunc512_min_cos"] = float(np.min(np.sum(P0x_sub * P0b[chg], 1)))
RES["notes"]["P0bf16_vs_P0fp16_cache_mean_cos"] = float(np.mean(np.sum(P0b * P0, 1)))
RES["notes"]["section_chars_mean"] = float(np.mean([len(s) for s in sec6k]))
RES["notes"]["section_changed_by_clip12k"] = int(sum(a != b for a, b in zip(sec6k, sec12k)))
RES["notes"]["section_fallback_whole_text"] = int(sum(1 for r, s in zip(rows, sec6k)
                                                      if s[:80] == common.prod_clean_posting(r["text"], 0).strip()[:80]))
log("notes", RES["notes"])

QRi = enc([RESUME], 4096, prompt=qp(I_RESUME), tag="Q_resume")[0]
QLi = enc(LANES, 512, prompt=qp(I_LANE))
QN = enc(NEGS, 512)
QLR = enc([f"{l} Candidate: {SUMMARY}" for l in LANES], 1024, prompt=qp(I_RESUME))
RES["vram_gib"]["embed_peak_overall"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

# ---------------------------------------------------------------- scoring
gate_keep = np.array([bool((r.get("gate") or {}).get("keep")) for r in rows])


def neg_pen(V, lam):
    neg = (V @ QN.T).max(1)
    tau = float(np.median(neg[gate_keep]))          # production: median over tonight's gated slate
    return lam * np.maximum(0.0, neg - tau)


def s_v5(V, lam=0.5):
    return 0.5 * (V @ QRi) + 0.5 * (V @ QLi.T).max(1) - (neg_pen(V, lam) if lam else 0.0)


def s_qlrn(V, lam=0.5):
    return (V @ QLR.T).max(1) - neg_pen(V, lam)


def s_q0(V):
    return np.array([common.alignment_score(v, pvec, pfac) for v in V])


S = {
    "V5V1": ("P0 stored postings | 0.5 QRi + 0.5 max QLi - 0.5 neg penalty (slate median)", s_v5(P0)),
    "V5V1_noN": ("P0 | 0.5 QRi + 0.5 max QLi, no negative penalty", s_v5(P0, 0)),
    "V5V1_lam1": ("P0 | V5V1 with lambda 1.0", s_v5(P0, 1.0)),
    "V5_QLRN": ("P0 | max(lane+resume-summary queries) - 0.5 neg", s_qlrn(P0)),
    "V3_Q0": ("P3 section1024 postings | production profile+facets", s_q0(P3)),
    "V3": ("P3 section1024 | V5V1 profile", s_v5(P3)),
    "V3_QLRN": ("P3 section1024 | QLRN", s_qlrn(P3)),
    "V3_clip12k": ("P3 section1024 over 12000-char ingest clip | V5V1", s_v5(P3x)),
    "CLIP12k_V0": ("ingest clip 12000 under the current trunc512 scheme = V0 vectors (prodscore sees the longer text)", s_q0(P0)),
}

del model
import gc  # noqa: E402
gc.collect()
torch.cuda.empty_cache()

# ---------------------------------------------------------------- V6 reranker
RR_PATH = os.environ.get("RERANKER", "/scratch/lmk04992/jseval/embed/models/Qwen3-Reranker-4B")
rr = None
if os.path.exists(os.path.join(RR_PATH, "config.json")):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.reset_peak_memory_stats()
    rtok = AutoTokenizer.from_pretrained(RR_PATH, padding_side="left")
    rm = AutoModelForCausalLM.from_pretrained(RR_PATH, dtype=torch.bfloat16).cuda().eval()
    RES["vram_gib"]["rerank_weights"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    yes_id, no_id = rtok.convert_tokens_to_ids("yes"), rtok.convert_tokens_to_ids("no")
    pre = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
           "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    suf = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    rq = f"{SUMMARY} " + " ".join(SKILLS)
    INSTR = ("Given an early-career candidate's resume (MS Statistics 2026, 0-2 years), judge whether he should "
             "apply to this job posting. Answer yes only if ALL hold: the role is in the United States or "
             "US-remote; it is entry-level or early-career (not senior, staff, principal, lead or manager, and "
             "does not require 5+ years); it is not wet-lab or bench work; it is not a fellowship, internship, "
             "sales or recruiting role; and it is in one of his lanes: forward-deployed or solutions "
             "engineering, applied AI/ML engineering, research engineering, ML infrastructure / inference / "
             "GPU performance, LLM evaluation or agents, or ML data science.")
    docs = [rtok.decode(rtok(r["clean"], add_special_tokens=False)["input_ids"][:2048]) for r in rows]
    texts = [f"{pre}<Instruct>: {INSTR}\n<Query>: {rq}\n<Document>: {d}{suf}" for d in docs]
    order = np.argsort([len(t) for t in texts])
    rr = np.zeros(N, dtype=np.float32)
    ntoks = []

    def run_rr(keep1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        with torch.no_grad():
            for b in range(0, len(order), 4):
                idx = order[b:b + 4]
                x = rtok([texts[k] for k in idx], padding=True, truncation=True, max_length=3072,
                         return_tensors="pt").to("cuda")
                ntoks.append(int(x["attention_mask"].sum()))
                kw = {"logits_to_keep": 1} if keep1 else {}
                lg = rm(**x, **kw).logits[:, -1, :]
                pair = torch.stack([lg[:, no_id], lg[:, yes_id]], 1).float()
                rr[idx] = torch.softmax(pair, 1)[:, 1].cpu().numpy()
        torch.cuda.synchronize()
        return time.time() - t, torch.cuda.max_memory_allocated() / 2**30

    try:
        dt, pk = run_rr(True)
        RES["notes"]["rerank_logits_to_keep"] = True
    except TypeError:
        dt, pk = run_rr(False)
        RES["notes"]["rerank_logits_to_keep"] = False
    RES["vram_gib"]["rerank_peak"] = round(pk, 2)
    RES["secs"]["rerank"] = round(dt, 1)
    RES["per_1k_s"]["rerank_pairs"] = round(1000 * dt / N, 1)
    RES["notes"]["rerank_mean_tokens_per_pair"] = round(sum(ntoks) / N, 0)
    log(f"reranker: {N} pairs {dt:.1f}s peak {pk:.2f} GiB")
    del rm
    gc.collect()
    torch.cuda.empty_cache()


def pct(x):
    """percentile rank in [0,1] over the whole dataset (ties averaged)."""
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):              # average ties
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r / (len(x) - 1)


if rr is not None:
    S["V6_rr"] = ("Qwen3-Reranker-4B p(yes), constraint instruction, alone", rr.astype(np.float64))
    S["V6_fuse_V5"] = ("0.5 rank(RR4B) + 0.5 rank(V5V1)", 0.5 * pct(rr) + 0.5 * pct(S["V5V1"][1]))
    S["V6_fuse_V3"] = ("0.5 rank(RR4B) + 0.5 rank(V3)", 0.5 * pct(rr) + 0.5 * pct(S["V3"][1]))
    S["V6_fuse_V0"] = ("0.5 rank(RR4B) + 0.5 rank(V0 align)", 0.5 * pct(rr) + 0.5 * pct(s_q0(P0)))

# ---------------------------------------------------------------- write results (+ prodscore versions)
os.makedirs(common.RESULTS, exist_ok=True)
lb = open(os.path.join(common.RESULTS, "leaderboard.tsv"), "a")


def emit(name, desc, arr, text_override=None):
    scores = {d: float(s) for d, s in zip(ids, arr)}
    res = {"variant": name, "desc": desc, "spec": {"round": 1, "name": name}, **common.score_all(rows, scores),
           "scores": {d: round(s, 6) for d, s in scores.items()}}
    json.dump(res, open(os.path.join(common.RESULTS, f"embed_{name}.json"), "w"), indent=1)
    print("\n".join(common.summary_lines(name, desc, res)), flush=True)
    lb.write(common.leaderboard_row(time.strftime("%Y-%m-%d %H:%M"), name, res, res["spec"]))
    return scores


def prodscore_text(rows_, align, texts=None):
    if texts is None:
        return eval_embed.prodscore(rows_, align)
    rr_ = [dict(r, text=texts.get(r["doc_id"], r["text"])) for r in rows_]
    return eval_embed.prodscore(rr_, align)


full_texts = {d: t for d, t in FULL.items()}
for name, (desc, arr) in S.items():
    sc = emit(f"R1_{name}", desc, arr)
    ov = full_texts if "clip12k" in name.lower() else None
    ps = prodscore_text(rows, sc, ov)
    emit(f"R1_{name}_ps", desc + " x production multipliers", np.array([ps[d] for d in ids]))
lb.close()

np.savez(os.path.join(common.RESULTS, "r1_raw.npz"), ids=np.array(ids), P3=P3, P3x=P3x, QRi=QRi, QLi=QLi, QN=QN,
         QLR=QLR, rr=(rr if rr is not None else np.zeros(N)),
         **{k: v[1] for k, v in S.items()})
RES["wall_s"] = round(time.time() - T0, 1)
json.dump(RES, open(os.path.join(common.RESULTS, "r1_resources.json"), "w"), indent=1)
log(json.dumps(RES, indent=1))
