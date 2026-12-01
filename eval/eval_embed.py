#!/usr/bin/env python3
"""Embedding-stage (FIT) eval: score every dataset row with a variant's
profile representation + posting embedding, then report
  - fit AUCs on the hand-graded set (relevant = apply|stretch vs reject), and
  - ranking metrics (NDCG@12, P@12, R@30, mean rank of 'apply') in the
    labeled + background pools (see common.pools for pool definitions).

The score is the production 'align' = trajectory_engine.alignment_score
(0.5 * pooled cosine + 0.5 * mean of top-2 facet cosines) unless the variant
changes it. V0 reproduces production exactly (see VARIANTS['V0']).

Usage (inside agent_env.sif, GPU for model variants):
  python3 eval_embed.py --variant V0,V0_stored,V0_pooled
  python3 eval_embed.py --variant MYTRY --spec '{"base": "V0", "max_seq": 2048}'
  python3 eval_embed.py --list
Outputs: results/embed_<variant>.json (metrics + per-doc scores) and one row
per variant appended to results/leaderboard.tsv.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

QWEN_QUERY_INSTRUCT = ("Instruct: Given a job candidate's profile, retrieve job postings "
                       "this early-career candidate is qualified for and would be a strong fit for\nQuery: ")

# ---------------------------------------------------------------------------
# Variant registry. Every field has a production default (= V0). A loop
# iteration adds a new entry (or passes --spec) - never edit V0.
# ---------------------------------------------------------------------------
BASE = {
    "model": "Qwen/Qwen3-Embedding-8B",   # nightly_analyze.sbatch: HF-cache hit -> 8B
    "max_seq": 512,                       # trajectory_engine HARD cap min(...,512)
    "fp16": True,                         # model.half() on cuda
    "doc_clip": 6000,                     # texts[:6000] after html clean
    "doc_prompt": None,                   # production encodes postings raw
    "query_prompt": None,                 # ... and the profile raw
    "profile": "prod_recompute",          # skills(prod profile.json) 0.6 + corpus 0.4
    "facets": "prod",                     # expertise items + per-project files
    "w_pooled": 0.5, "topk": 2,           # alignment_score blend
    "prodscore": False,                   # x _score_posting/_hard_constraints/_substance
    "doc_source": "model",                # 'stored' = use docs.embedding from the DB
    "batch": 16,
}
VARIANTS = {
    "V0":          {"desc": "PRODUCTION: Qwen3-Emb-8B, 512 tok, raw text, 0.6 skills+0.4 corpus, prod facets, 0.5/0.5 blend"},
    "V0_stored":   {"desc": "production vectors as stored: docs.embedding + prod profile.npy/facets.npy (no GPU)",
                    "doc_source": "stored", "profile": "prod_cached", "facets": "prod_cached", "model": None},
    "V0_pooled":   {"desc": "V0 embeddings, pooled cosine only (no facets)", "w_pooled": 1.0},
    "V0_facets":   {"desc": "V0 embeddings, top-2 facet cosine only", "w_pooled": 0.0},
    "V0_prodscore": {"desc": "V0 align (rank-stretched) x production posting multipliers "
                             "(_score_posting, _hard_constraints, _substance_penalty; no freshness/taste/LCA)",
                     "prodscore": True},
    "R1_resume":   {"desc": "profile = resume.tex plain text (embed_text), no facets", "profile": "resume", "facets": "none"},
    "R2_resume_facets": {"desc": "profile = resume.tex, prod facets kept", "profile": "resume"},
    "I1_instruct": {"desc": "Qwen3 query instruction on profile+facets (docs raw)", "query_prompt": QWEN_QUERY_INSTRUCT},
    "I2_instruct_resume": {"desc": "Qwen3 query instruction, profile = resume.tex, no facets",
                           "query_prompt": QWEN_QUERY_INSTRUCT, "profile": "resume", "facets": "none"},
    "L1_len2048":  {"desc": "V0 but 2048-token cap for postings (8B accepts 32k)", "max_seq": 2048, "batch": 4},
    "S1_emb06b":   {"desc": "Qwen3-Embedding-0.6B, otherwise V0", "model": "Qwen/Qwen3-Embedding-0.6B"},
    "S2_bge_large": {"desc": "bge-large-en-v1.5 (previous production), otherwise V0", "model": "BAAI/bge-large-en-v1.5"},
}


def resolve(name, spec_json=None):
    v = copy.deepcopy(BASE)
    spec = dict(VARIANTS.get(name, {}))
    if spec_json:
        extra = json.loads(spec_json)
        base = extra.pop("base", None)
        if base:
            spec = {**VARIANTS[base], **extra}
        else:
            spec.update(extra)
    v.update(spec)
    v["name"] = name
    return v


_models = {}


def get_model(v):
    key = (v["model"], v["max_seq"], v["fp16"])
    if key not in _models:
        import torch
        from sentence_transformers import SentenceTransformer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[embed] loading {v['model']} on {dev} (max_seq {v['max_seq']}, fp16 {v['fp16']})", flush=True)
        m = SentenceTransformer(v["model"], device=dev)
        m.max_seq_length = min(int(getattr(m, "max_seq_length", 512) or 512), v["max_seq"]) \
            if v["max_seq"] <= 512 else v["max_seq"]
        if dev == "cuda" and v["fp16"]:
            m.half()
        _models.clear()        # one model resident at a time
        _models[key] = m
    return _models[key]


def doc_embeddings(v, rows):
    ids = [r["doc_id"] for r in rows]
    if v["doc_source"] == "stored":
        sid = json.load(open(os.path.join(common.DATA, "prod_emb_ids.json")))
        mat = np.load(os.path.join(common.DATA, "prod_emb.npy"))
        pos = {d: i for i, d in enumerate(sid)}
        missing = [d for d in ids if d not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} rows lack a stored embedding")
        return {d: mat[pos[d]] for d in ids}
    key = hashlib.sha1(json.dumps([v["model"], v["max_seq"], v["fp16"], v["doc_clip"], v["doc_prompt"], ids]).encode()).hexdigest()[:16]
    cdir = os.path.join(common.RESULTS, "cache")
    os.makedirs(cdir, exist_ok=True)
    cpath = os.path.join(cdir, f"docs_{key}.npy")
    if os.path.exists(cpath):
        mat = np.load(cpath)
    else:
        m = get_model(v)
        texts = [(r["clean"][:v["doc_clip"]] if v["doc_clip"] else r["clean"]) for r in rows]
        if v["doc_prompt"]:
            texts = [v["doc_prompt"] + t for t in texts]
        t0 = time.time()
        mat = m.encode(texts, convert_to_numpy=True, batch_size=v["batch"], show_progress_bar=False).astype(np.float32)
        print(f"[embed] {len(texts)} postings in {time.time() - t0:.1f}s", flush=True)
        np.save(cpath, mat)
    return {d: mat[i] for i, d in enumerate(ids)}


def profile_rep(v):
    """-> (profile_vec or None, facets matrix or None, info)."""
    pj = json.load(open(os.path.join(common.PROFILE_CACHE, "profile.json")))
    info = {}
    if v["profile"] == "prod_cached":
        vec = np.load(os.path.join(common.PROFILE_CACHE, "profile.npy"))
    elif v["profile"] == "prod_recompute":
        # profile_engine.build_candidate_profile, embedding section, with the
        # LLM-structured expertise_matrix taken from the production cache.
        m = get_model(v)
        qp = v["query_prompt"]
        corpus = common.read_profile_corpus()
        skills_text = ". ".join(pj.get("expertise_matrix") or [])
        corpus_vec = common.embed_text(m, corpus[:30_000], qp)
        vec = (0.6 * common.embed_text(m, skills_text, qp) + 0.4 * corpus_vec) if skills_text else corpus_vec
        info["corpus_sha1_matches_prod"] = hashlib.sha1(corpus.encode()).hexdigest() == pj.get("_corpus_sha1")
    elif v["profile"] == "resume":
        m = get_model(v)
        vec = common.embed_text(m, common.resume_plain(), v["query_prompt"])
    elif v["profile"] == "none":
        vec = None
    else:
        raise SystemExit(f"unknown profile mode {v['profile']}")

    if v["facets"] == "none":
        facets = None
    elif v["facets"] == "prod_cached":
        facets = np.load(os.path.join(common.PROFILE_CACHE, "profile_facets.npy"))
    else:
        m = get_model(v)
        qp = v["query_prompt"]
        fl = []
        if v["facets"] in ("prod", "expertise_only"):
            fl += [common.embed_text(m, s, qp) for s in (pj.get("expertise_matrix") or []) if s]
        if v["facets"] in ("prod", "projects_only"):
            for name, text in common.read_profile_files():
                low = name.lower()
                if not text.strip() or "resume" in low or "cv" in low:
                    continue
                fl.append(common.embed_text(m, text[:12_000], qp))
        facets = np.stack(fl) if fl else None
    return vec, facets, info


def prodscore(rows, align):
    """align (rank-stretched like _stretch_align) x production posting multipliers."""
    sys.path.insert(0, common.PROD_CODE)
    os.environ.setdefault("JOB_SWARM_DB", os.path.join(common.ROOT, "db", "job_swarm.snap.db"))
    os.environ.setdefault("JOB_SWARM_DATA", os.path.join(common.ROOT, "scratch_data"))
    import js_graph
    ps = []
    for r in rows:
        ex = dict(r["extra"])
        g = r.get("gate") or {}
        if g.get("lane"):
            ex["lane"] = g["lane"]
        if g.get("tags"):
            ex["stretch"] = g["tags"][0]
        ps.append({"doc_id": r["doc_id"], "title": r["title"], "extra": ex, "align": align[r["doc_id"]]})
    js_graph._stretch_align(ps)
    out = {}
    for p, r in zip(ps, rows):
        if len((r["text"] or "").strip()) < 200:
            p["extra"]["desc_unfetched"] = True
        hc, _ = js_graph._hard_constraints(r["text"], r["title"])
        sub, _ = js_graph._substance_penalty(r["text"], r["title"])
        out[r["doc_id"]] = js_graph._score_posting(p) * hc * sub
    return out


def sanity(v, rows, demb, pvec):
    """Exactness checks vs what production stored (only meaningful for V0-like variants)."""
    out = {}
    try:
        sid = json.load(open(os.path.join(common.DATA, "prod_emb_ids.json")))
        smat = np.load(os.path.join(common.DATA, "prod_emb.npy"))
        if smat.shape[1] != len(next(iter(demb.values()))):
            return {"note": f"dim {len(next(iter(demb.values())))} != production {smat.shape[1]} - no exactness check"}
        cs = [common.cosine(demb[d], smat[i]) for i, d in enumerate(sid) if d in demb]
        if cs:
            out["doc_cos_vs_stored_mean"] = float(np.mean(cs))
            out["doc_cos_vs_stored_min"] = float(np.min(cs))
        pn = np.load(os.path.join(common.PROFILE_CACHE, "profile.npy"))
        if pvec is not None and len(pn) == len(pvec):
            out["profile_cos_vs_prod"] = common.cosine(pvec, pn)
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def run(v, rows):
    t0 = time.time()
    demb = doc_embeddings(v, rows)
    pvec, facets, info = profile_rep(v)
    align = {d: common.alignment_score(e, pvec, facets, v["w_pooled"], v["topk"]) for d, e in demb.items()}
    scores = prodscore(rows, align) if v["prodscore"] else align
    res = {"variant": v["name"], "spec": {k: v[k] for k in v if k != "desc"}, "desc": v.get("desc"),
           **common.score_all(rows, scores), "info": info,
           "sanity": sanity(v, rows, demb, pvec) if v["doc_source"] == "model" else {},
           "n_facets": 0 if facets is None else int(len(facets)), "secs": round(time.time() - t0, 1)}
    bg = [r for r in rows if r["set"] == "background" and r.get("bg_grade")]
    if bg:
        res["bg_contamination"] = {"n_graded": len(bg),
                                   "n_fit": sum(1 for r in bg if r["bg_grade"] in ("apply", "stretch"))}
    res["scores"] = {d: round(float(s), 6) for d, s in scores.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="V0")
    ap.add_argument("--spec", default=None, help="JSON overrides (optionally {'base': NAME, ...})")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, s in VARIANTS.items():
            print(f"{k:22s} {s['desc']}")
        return
    rows = common.load_dataset(a.dataset)
    os.makedirs(common.RESULTS, exist_ok=True)
    lb = os.path.join(common.RESULTS, "leaderboard.tsv")
    new = not os.path.exists(lb)
    with open(lb, "a") as L:
        if new:
            L.write(common.LB_HEADER)
        for name in a.variant.split(","):
            v = resolve(name, a.spec)
            res = run(v, rows)
            with open(os.path.join(common.RESULTS, f"embed_{name}.json"), "w") as f:
                json.dump(res, f, indent=1)
            print("\n" + "\n".join(common.summary_lines(name, v.get("desc"), res)))
            if res["sanity"]:
                print(f"  sanity {res['sanity']}")
            if res["info"]:
                print(f"  info {res['info']}")
            L.write(common.leaderboard_row(time.strftime("%Y-%m-%d %H:%M"), name, res,
                                           {k: v[k] for k in v if k not in ("desc", "name")}))
            L.flush()


if __name__ == "__main__":
    main()
