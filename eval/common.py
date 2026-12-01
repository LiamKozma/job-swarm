"""Shared pieces of the JobSwarm offline eval harness.

Everything here is either (a) a VERBATIM copy of the production logic the
harness must reproduce (text cleaning, embed_text chunking, alignment_score,
profile corpus reading) or (b) metric code. Production source of truth:
prod_code/ (a copy of /scratch/lmk04992/quant_swarm/job_swarm taken at
dataset-build time). If production changes, re-copy and re-run the baseline.
"""
import glob
import html
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("JSEVAL_ROOT", os.path.dirname(HERE))   # .../jseval
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
PROD_CODE = os.path.join(ROOT, "prod_code")
PROFILE_DIR = os.path.join(ROOT, "profile")               # copy of job_swarm/profile/*.md
PROFILE_CACHE = os.path.join(ROOT, "profile_cache")       # copy of prod profile.json/.npy
RESUME_TEX = os.path.join(HERE, "inputs", "resume.tex")

# --------------------------------------------------------------------------
# (a) production copies
# --------------------------------------------------------------------------
_CHUNK_WORDS = 350                               # trajectory_engine._CHUNK_WORDS
_AUDIT_HEADING = re.compile(r'(?im)^\s*#{1,6}\s+(?:self-?audit|claims audit)\b')


def prod_clean_posting(text: str, clip: int = 6000) -> str:
    """trajectory_engine.run_filter_engine step 2: the exact string that is
    embedded for a posting (double-unescape, strip tags, squeeze ws, [:6000])."""
    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(text or ""))))
    return t[:clip] if clip else t


def strip_audit(text: str) -> str:
    return _AUDIT_HEADING.split(text, maxsplit=1)[0].rstrip()


def read_profile_files(profile_dir: str = PROFILE_DIR) -> list:
    """profile_engine._read_profile_files (README skipped, audit stripped)."""
    paths = sorted(glob.glob(os.path.join(profile_dir, "*.txt"))
                   + glob.glob(os.path.join(profile_dir, "*.md")))
    out = []
    for p in paths:
        if os.path.basename(p).upper().startswith("README"):
            continue
        with open(p, errors="replace") as f:
            out.append((os.path.basename(p), strip_audit(f.read())))
    return out


def read_profile_corpus(profile_dir: str = PROFILE_DIR) -> str:
    return "\n\n".join(f"===== {name} =====\n{text}"
                       for name, text in read_profile_files(profile_dir))


def embed_text(model, text: str, prompt: str = None) -> np.ndarray:
    """trajectory_engine.embed_text: 350-word chunks, mean-pooled (unnormalised).
    `prompt` (None in production) is prepended to every chunk for instruct variants."""
    words = (text or "").split()
    if not words:
        return np.zeros(model.get_sentence_embedding_dimension(), dtype=np.float32)
    chunks = [" ".join(words[i: i + _CHUNK_WORDS]) for i in range(0, len(words), _CHUNK_WORDS)]
    if prompt:
        chunks = [prompt + c for c in chunks]
    emb = model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    return emb.mean(axis=0).astype(np.float32)


def cosine(a, b) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def alignment_score(state_vec, profile_vec, facets=None, w_pooled: float = 0.5, topk: int = 2) -> float:
    """trajectory_engine.alignment_score (w_pooled=0.5, topk=2 = production)."""
    pooled = cosine(state_vec, profile_vec) if profile_vec is not None else 0.0
    if facets is None or len(facets) == 0:
        return pooled
    ns = float(np.linalg.norm(state_vec))
    if ns == 0.0:
        return pooled
    fn = facets / np.maximum(np.linalg.norm(facets, axis=1, keepdims=True), 1e-12)
    sims = fn @ (state_vec / ns)
    top = np.sort(sims)[-topk:] if len(sims) >= topk else sims
    if profile_vec is None:
        return float(np.mean(top))
    return float(w_pooled * pooled + (1 - w_pooled) * float(np.mean(top)))


def tex_plain(s: str) -> str:
    """js_graph._tex_plain."""
    s = re.sub(r"\\(?:textbf|textit|emph|bfseries|itshape)\s*", "", s)
    s = re.sub(r"\\([%&$#_])", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = s.replace("{", " ").replace("}", " ").replace("~", " ")
    s = s.replace("--", "-")
    return " ".join(s.split())


def resume_plain(path: str = RESUME_TEX) -> str:
    """Whole resume body (after \\begin{document}) as plain text, comments dropped."""
    tex = open(path).read()
    body = tex.split("\\begin{document}", 1)[-1].split("\\end{document}", 1)[0]
    body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("%"))
    body = re.sub(r"\\contact\{[^}]*\}", " ", body)            # phone/email: noise
    body = re.sub(r"\\section\{([^}]*)\}", r"\n\1:\n", body)
    return tex_plain(body)


# --------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------

def load_dataset(path: str = None) -> list:
    """Rows of data/dataset.jsonl, with inputs/bg_grades.json (hand grades of
    background rows) merged in at load time so grades can grow without a rebuild."""
    path = path or os.path.join(DATA, "dataset.jsonl")
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    bgp = os.path.join(HERE, "inputs", "bg_grades.json")
    bgg = json.load(open(bgp)) if os.path.exists(bgp) else {}
    for r in rows:
        if r["set"] == "background":
            g = bgg.get(r["doc_id"][:10])
            r["bg_grade"] = g["grade"] if g else None
            r["bg_reason"] = g.get("reason") if g else None
    return rows


# --------------------------------------------------------------------------
# (b) metrics
# --------------------------------------------------------------------------
FILTER_REASONS = {"geography", "bench", "contract/fellowship", "duplicate"}
FIT_NEG_REASONS = {"wrong-field", "seniority"}


def auc(pos_scores, neg_scores) -> float:
    """Mann-Whitney AUC with ties = 0.5."""
    pos, neg = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def ndcg_at_k(gains_in_rank_order, all_gains, k: int) -> float:
    g = np.asarray(gains_in_rank_order[:k], float)
    dcg = float(np.sum((2 ** g - 1) / np.log2(np.arange(2, len(g) + 2))))
    ideal = np.sort(np.asarray(all_gains, float))[::-1][:k]
    idcg = float(np.sum((2 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2))))
    return dcg / idcg if idcg > 0 else float("nan")


def pool_metrics(items: list, scores: dict, k_ndcg: int = 12, k_p: int = 12, k_r: int = 30) -> dict:
    """items: dataset rows in the pool (each with 'gain' >= 0 and 'grade').
    scores: doc_id -> score (higher = better). Ties broken by doc_id (stable)."""
    ranked = sorted(items, key=lambda r: (-scores[r["doc_id"]], r["doc_id"]))
    gains = [r["gain"] for r in ranked]
    pos = [i for i, r in enumerate(ranked) if r["gain"] > 0]
    n_pos = len(pos)
    apply_ranks = [i + 1 for i, r in enumerate(ranked) if r.get("grade") == "apply"]
    strong_ranks = [i + 1 for i, r in enumerate(ranked) if r["gain"] >= 2]
    return {
        "n_pool": len(ranked), "n_pos": n_pos,
        f"ndcg@{k_ndcg}": ndcg_at_k(gains, gains, k_ndcg),
        f"p@{k_p}": sum(1 for g in gains[:k_p] if g > 0) / k_p,
        f"r@{k_r}": (sum(1 for g in gains[:k_r] if g > 0) / n_pos) if n_pos else float("nan"),
        "mean_rank_apply": float(np.mean(apply_ranks)) if apply_ranks else float("nan"),
        "apply_ranks": apply_ranks,
        "mean_rank_gain2": float(np.mean(strong_ranks)) if strong_ranks else float("nan"),
        "median_rank_pos": float(np.median([i + 1 for i in pos])) if pos else float("nan"),
        "top12": [f"{'+' * int(r['gain']) or '-'} {r['title'][:60]}" for r in ranked[:12]],
        # chance level for this pool (positives are dense here - read every number against these)
        **random_baseline(items, k_ndcg, k_p, k_r),
    }


_RB_CACHE = {}


def random_baseline(items, k_ndcg=12, k_p=12, k_r=30, n=500, seed=0) -> dict:
    gains = tuple(sorted(r["gain"] for r in items))
    key = (gains, k_ndcg, k_p, k_r)
    if key not in _RB_CACHE:
        rng = np.random.default_rng(seed)
        g = np.array(gains, float)
        npos = int((g > 0).sum())
        nd, rr = [], []
        for _ in range(n):
            perm = rng.permutation(g)
            nd.append(ndcg_at_k(list(perm), list(g), k_ndcg))
            rr.append(((perm[:k_r] > 0).sum() / npos) if npos else float("nan"))
        _RB_CACHE[key] = {f"rand_ndcg@{k_ndcg}": float(np.mean(nd)), f"rand_p@{k_p}": npos / len(g),
                          f"rand_r@{k_r}": float(np.mean(rr)), "rand_mean_rank": (len(g) + 1) / 2}
    return _RB_CACHE[key]


def fit_metrics(rows: list, scores: dict) -> dict:
    """AUC(relevant vs irrelevant) on the hand-graded set (+ hand-graded background)."""
    g = [r for r in rows if r["set"] == "graded"]
    bgl = [r for r in rows if r["set"] == "background" and r.get("bg_grade")]
    bg_rel = [scores[r["doc_id"]] for r in bgl if r["bg_grade"] in ("apply", "stretch")]
    bg_neg = [scores[r["doc_id"]] for r in bgl if r["bg_grade"] == "reject" and r.get("bg_reason") in FIT_NEG_REASONS]
    rel = [scores[r["doc_id"]] for r in g if r["grade"] in ("apply", "stretch")]
    neg_fit = [scores[r["doc_id"]] for r in g if r["grade"] == "reject" and r["reason"] in FIT_NEG_REASONS]
    neg_all = [scores[r["doc_id"]] for r in g if r["grade"] == "reject"]
    app = [scores[r["doc_id"]] for r in g if r["grade"] == "apply"]
    rec = [scores[r["doc_id"]] for r in rows if r["set"] == "recall"]
    bg = [scores[r["doc_id"]] for r in rows if r["set"] == "background"]
    return {
        "auc_fit_excl_filter": auc(rel, neg_fit),     # PRIMARY: rel vs wrong-field+seniority
        "auc_fit_incl_filter": auc(rel, neg_all),     # rel vs every reject
        "auc_apply_vs_rest_graded": auc(app, [scores[r["doc_id"]] for r in g if r["grade"] != "apply"]),
        "auc_recallpos_vs_background": auc(rec, bg),
        # graded + hand-graded background, relevant vs wrong-field/seniority (largest labeled AUC)
        "auc_fit_labeled_all": auc(rel + bg_rel, neg_fit + bg_neg),
        # which failure mode: topic (wrong-field) vs eligibility (seniority)
        "auc_rel_vs_wrongfield": auc(rel + bg_rel, [scores[r["doc_id"]] for r in g + bgl
                                                    if (r.get("reason") or r.get("bg_reason")) == "wrong-field"
                                                    and (r.get("grade") == "reject" or r.get("bg_grade") == "reject")]),
        "auc_rel_vs_seniority": auc(rel + bg_rel, [scores[r["doc_id"]] for r in g + bgl
                                                   if (r.get("reason") or r.get("bg_reason")) == "seniority"
                                                   and (r.get("grade") == "reject" or r.get("bg_grade") == "reject")]),
        "n_bg_rel": len(bg_rel), "n_bg_neg_fit": len(bg_neg),
        "auc_allpos_vs_background": auc(rel + rec, bg),
        "n_rel": len(rel), "n_neg_fit": len(neg_fit), "n_neg_all": len(neg_all),
        "n_recall": len(rec), "n_background": len(bg),
    }


def pools(rows: list) -> dict:
    """The ranking pools every variant is scored on.

    positives = graded apply/stretch + recall (US, in DB); gain 2 = apply or
    recall 'strong', gain 1 = stretch / recall good|stretch.
    Background rows are UNLABELED and treated as gain 0 (assumption: a random
    live ats_jobs posting is almost never a fit; see bg_contamination in the
    results for the hand-graded estimate). Hand-graded background positives
    (bg_grade apply/stretch) are promoted to gain 1 in *_bgfix pools.
      excl  : filter-concern rejects (geo/bench/contract/dup) removed - they
              are the gates' job, not the embedder's
      incl  : every graded reject stays in the pool as a negative
      gated : excl, and background restricted to rows the PRODUCTION gate
              keeps (the realistic post-gate pool the nightly actually ranks)
      *_bgfix: same pool with the hand grades of background rows applied
              (bg apply -> gain 2, bg stretch -> gain 1). gated_bgfix is FULLY
              hand-labeled (all 41 gate-kept background rows were graded) and
              is the PRIMARY ranking pool.
    """
    def keep_excl(r):
        return not (r["set"] == "graded" and r["grade"] == "reject" and r["reason"] in FILTER_REASONS)
    excl = [r for r in rows if keep_excl(r)]
    incl = list(rows)
    gated = [r for r in excl if r["set"] != "background" or (r.get("gate") or {}).get("keep")]
    out = {"excl": excl, "incl": incl, "gated": gated}
    if any(r.get("bg_grade") for r in rows):
        def fix(pool):
            res = []
            for r in pool:
                if r.get("bg_grade") in ("apply", "stretch"):
                    r = dict(r, gain=2 if r["bg_grade"] == "apply" else 1,
                             grade=r["bg_grade"] if r["bg_grade"] == "apply" else r.get("grade"))
                res.append(r)
            return res
        out["gated_bgfix"] = fix(gated)
        out["excl_bgfix"] = fix(excl)
    return out


def fmt(x, nd=3):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


# --------------------------------------------------------------------------
# reporting shared by eval_embed.py and rescore.py
# --------------------------------------------------------------------------
PRIMARY_POOL = "gated_bgfix"
LB_HEADER = ("time\tvariant\tauc_fit_excl\tauc_fit_incl\tauc_fit_labeled_all\tndcg12_PRIMARY\tp12_PRIMARY"
             "\tr30_PRIMARY\tmeanrank_apply_PRIMARY\tndcg12_gated_bgunlab\tndcg12_excl\tndcg12_incl\tspec\n")


def score_all(rows: list, scores: dict) -> dict:
    out = {"fit": fit_metrics(rows, scores), "pools": {}}
    for pname, pool in pools(rows).items():
        out["pools"][pname] = pool_metrics(pool, scores)
    return out


def summary_lines(name: str, desc: str, m: dict) -> list:
    F, P = m["fit"], m["pools"]
    lines = [f"=== {name}: {desc or ''}",
             f"  AUC fit graded rel vs wrong-field+seniority {fmt(F['auc_fit_excl_filter'])} | vs all rejects "
             f"{fmt(F['auc_fit_incl_filter'])} | +graded background {fmt(F.get('auc_fit_labeled_all'))} | "
             f"apply-vs-rest {fmt(F['auc_apply_vs_rest_graded'])} | all-pos vs unlabeled bg {fmt(F['auc_allpos_vs_background'])}",
             f"  AUC (graded+bg-graded) rel vs wrong-field {fmt(F.get('auc_rel_vs_wrongfield'))} | rel vs seniority "
             f"{fmt(F.get('auc_rel_vs_seniority'))}"]
    for pn in (PRIMARY_POOL, "gated", "excl_bgfix", "excl", "incl"):
        if pn not in P:
            continue
        pm = P[pn]
        lines.append(f"  pool {pn:11s} n={pm['n_pool']:3d} pos={pm['n_pos']:2d}  NDCG@12 {fmt(pm['ndcg@12'])}  "
                     f"P@12 {fmt(pm['p@12'])}  R@30 {fmt(pm['r@30'])}  mean rank apply "
                     f"{fmt(pm['mean_rank_apply'], 1)} {pm['apply_ranks']}  median rank pos {fmt(pm['median_rank_pos'], 1)}"
                     f"   [chance: NDCG {fmt(pm['rand_ndcg@12'])} P {fmt(pm['rand_p@12'])} R {fmt(pm['rand_r@30'])} "
                     f"rank {fmt(pm['rand_mean_rank'], 1)}]")
    return lines


def leaderboard_row(tstamp: str, name: str, m: dict, spec: dict) -> str:
    F, P = m["fit"], m["pools"]
    pp = P.get(PRIMARY_POOL, P["gated"])
    return "\t".join([tstamp, name, fmt(F["auc_fit_excl_filter"]), fmt(F["auc_fit_incl_filter"]),
                      fmt(F.get("auc_fit_labeled_all")), fmt(pp["ndcg@12"]), fmt(pp["p@12"]), fmt(pp["r@30"]),
                      fmt(pp["mean_rank_apply"], 1), fmt(P["gated"]["ndcg@12"]), fmt(P["excl"]["ndcg@12"]),
                      fmt(P["incl"]["ndcg@12"]), json.dumps(spec)]) + "\n"


def paired_bootstrap(rows: list, scores_a: dict, scores_b: dict, n: int = 1000, seed: int = 0,
                     pool: str = PRIMARY_POOL) -> dict:
    """Paired bootstrap (resample pool items with replacement) of B - A on the
    primary pool's NDCG@12 / P@12 / mean-rank-apply and on auc_fit_labeled_all.
    A loop iteration 'beats' the baseline only if the 90% CI of the NDCG@12
    delta excludes 0 (report it either way)."""
    items = pools(rows)[pool]
    rng = np.random.default_rng(seed)
    deltas = {"ndcg@12": [], "p@12": [], "auc_labeled": []}
    lab = [r for r in items if r["set"] != "background" or r.get("bg_grade")]
    for _ in range(n):
        samp = [items[i] for i in rng.integers(0, len(items), len(items))]
        # duplicate rows need distinct ids for ranking
        s2 = [dict(r, doc_id=f"{r['doc_id']}#{j}") for j, r in enumerate(samp)]
        sa = {x["doc_id"]: scores_a[x["doc_id"].split("#")[0]] for x in s2}
        sb = {x["doc_id"]: scores_b[x["doc_id"].split("#")[0]] for x in s2}
        ma, mb = pool_metrics(s2, sa), pool_metrics(s2, sb)
        deltas["ndcg@12"].append(mb["ndcg@12"] - ma["ndcg@12"])
        deltas["p@12"].append(mb["p@12"] - ma["p@12"])
        pos = [r for r in samp if r["gain"] > 0]
        neg = [r for r in samp if r["gain"] == 0 and r in lab]
        if pos and neg:
            deltas["auc_labeled"].append(auc([scores_b[r["doc_id"]] for r in pos], [scores_b[r["doc_id"]] for r in neg])
                                         - auc([scores_a[r["doc_id"]] for r in pos], [scores_a[r["doc_id"]] for r in neg]))
    return {k: {"mean": float(np.mean(v)), "ci90": [float(np.percentile(v, 5)), float(np.percentile(v, 95))],
                "p_b_better": float(np.mean(np.array(v) > 0))} for k, v in deltas.items() if v}
