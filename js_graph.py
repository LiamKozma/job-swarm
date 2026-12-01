"""
Job Swarm - LangGraph DAG (analysis stage, runs alongside vLLM on gpu_p).

    profile_loader -> trajectory_filter -> llm_audit -> strategy_synthesis
                             |
    application_forge -> artifact_nominator -> compile_review

Same conventions as the quant swarm: async nodes, disk-pointer state, the
70B model reached over the local vLLM OpenAI endpoint. The terminal node
produces a HUMAN review queue - the swarm drafts, the candidate sends.
"""

import ast
import asyncio
import glob
import hashlib
import html
import json
import os
import random
import re
import shutil
from datetime import datetime, timezone

import aiohttp
import numpy as np
from langgraph.graph import END, START, StateGraph

import profile_engine
import swarm_db
import trajectory_engine
from ingest_engines import latest_ingest_payload
from js_state import JobSwarmState

# ---------------------------------------------------------------------------
# Paths - override on the cluster via environment (see job_swarm_nightly.sh)
# ---------------------------------------------------------------------------
DATA_ROOT     = os.environ.get("JOB_SWARM_DATA", "./data")
RAW_DIR       = os.path.join(DATA_ROOT, "raw")
TELEMETRY_DIR = os.path.join(DATA_ROOT, "telemetry")
PROFILE_CACHE = os.path.join(DATA_ROOT, "profile_cache")
REPORTS_DIR   = os.environ.get(
    "JOB_SWARM_REPORTS", os.path.expanduser("~/job_swarm_reports")
)

VLLM_URL   = os.environ.get("VLLM_URL", "http://localhost:8000/v1/chat/completions")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "/data/models/llama-3-70b-instruct-awq")
# Cross-model critic (2026-07-06): a SECOND base model, different lab/family,
# served on its own port when the night got 4 GPUs (nightly_analyze.sbatch
# sets both envs, or neither). Same-model self-review rewards its own
# blind spots; a cross-family critic with a kill mandate is the cheapest
# defense. Unset -> critic calls transparently run on the primary model.
VLLM_CRITIC_URL   = os.environ.get("VLLM_CRITIC_URL", "")
VLLM_CRITIC_MODEL = os.environ.get("VLLM_CRITIC_MODEL", "")

AUDIT_TOP_N = int(os.environ.get("JOB_SWARM_AUDIT_N", "60"))
# 8 (was 12): the 2026-07-05 audit found the marginal slots went to
# undeliverable or dead-end targets; depth beats volume at realistic
# 8-12% reply rates, and the human sends 2-5/week anyway.
MEMO_TOP_M  = int(os.environ.get("JOB_SWARM_MEMO_M", "8"))
# 0.45 (was 0.55): the auditor is instructed to be calibrated ("most orgs
# below 0.5"), so a 0.55 hard floor left 11 of 12 memo slots empty nightly.
MEMO_MIN_ALIGNMENT = float(os.environ.get("JOB_SWARM_MEMO_MIN_ALIGN", "0.45"))
# ε-greedy: reserve up to this many memo slots for randomly-drawn orgs from
# the 0.30-floor band. Without exploration the prescore weights can never be
# calibrated against reply outcomes - there's no counterfactual data.
EXPLORE_SLOTS = int(os.environ.get("JOB_SWARM_EXPLORE_SLOTS", "2"))
APP_TOP_K   = int(os.environ.get("JOB_SWARM_APP_K", "8"))

# Shared writing constraints for everything a human might send. The goal is
# text that reads like a busy engineer wrote it, because a human will edit
# and send it under their own name.
_STYLE_RULES = (
    "STYLE RULES (hard constraints):\n"
    "- Banned words/phrases: 'leverage', 'spearheaded', 'passionate', 'delve', "
    "'seamless(ly)', 'cutting-edge', 'showcase', 'utilize', 'robust', 'excited to', "
    "'I am writing to', 'aligns perfectly', 'proven track record', 'hit the ground "
    "running'.\n"
    "- No exclamation points. No rhetorical questions. No bullet-point emoji.\n"
    "- Prefer short declarative sentences; vary length; concrete nouns and numbers "
    "over adjectives.\n"
    "- NEVER invent numbers, metrics, or accomplishments. Where a quantity would "
    "strengthen a claim but is unknown, insert a bracketed prompt for the human, "
    "e.g. '[ADD REAL NUMBER: dataset row count]'.\n"
    "- If it would sound natural on LinkedIn, rewrite it."
)

_LLM_SEMAPHORE = asyncio.Semaphore(4)   # vLLM batches internally; 4 in flight is plenty

# =====================================================================
# CANDIDATE PERSONA (2026-09-28 rank fix) - THE one place the posting
# re-rank's picture of Liam lives. The old re-rank prompt hard-coded a
# July persona ("his actual depth is research and modeling ... rank infra
# roles BELOW research-scientist / quant / comp-bio") that contradicted the
# Sep-10 resume headline and the 2026-09-01 priority lane; the audit found
# the re-rank order ANTI-correlated with the swarm's own score on 7/8 nights.
# At run time _candidate_persona() prefers the Summary + Skills of the
# current resume.tex (JOB_SWARM_RESUME_TEX, or <profile dir>/resume.tex, or
# <profile dir>/../resume/generated/master/resume.tex) and falls back to
# CANDIDATE_PERSONA below. _PERSONA_LANES (Liam's binding lane decisions,
# 2026-09-28) is always appended. Edit HERE when the resume moves.
# =====================================================================
CANDIDATE_PERSONA = (
    "Liam Kozma - M.S. Statistics (UGA, completed May 2026); early career "
    "(part-time data-science contracting for USACE/ERDC, Aug 2024 - Aug 2026, no "
    "full-time industry SWE years). Headline: GPU and LLM systems engineer. "
    "qecdrift: CuPy GPU particle filter for quantum error-correction drift "
    "(1M particles at ~2 ms/update on an H100, GPU/CPU "
    "parity tests; replay of Google's 105-qubit Willow data). Two nightly "
    "multi-stage LLM pipelines on SLURM under vLLM (Llama-3.3-70B AWQ on "
    "2x A100) with calibrated LLM-as-judge evals, "
    "guided-JSON decoding fallback ladders, CUDA-OOM batch halving, vLLM "
    "readiness probes, LangGraph. vigil: headless Claude Code agent harness "
    "with tool-permission sandboxing and compile-repair loops. Statistics: "
    "Bayesian inference/MCMC, particle filters, isotonic calibration, FDR "
    "control. Thesis + Springer chapter: protein-language-model transfer "
    "(heads over frozen ESM-2/ESM-C). B.S. Biochemical Engineering (bench "
    "years are background only - bench/wet-lab roles are out of scope).")
_PERSONA_LANES = (
    "TOP lanes (rank these first when he clears the screen): forward-deployed "
    "engineer, applied AI/ML engineer, research engineer, ML infrastructure / "
    "inference / GPU performance engineer, LLM evals / agents / devtools "
    "engineer, AI solutions engineer, ML-focused data scientist - at AI labs, "
    "AI-infra companies (inference, GPU cloud, serving), applied-AI / FDE "
    "startups and LLM eval / agent / devtools companies. SECONDARY: "
    "computational roles at bio-ML / protein-design startups, QEC / decoding "
    "/ software roles at quantum companies, ML / GPU-infra roles at ML-heavy "
    "quant firms, national labs / federal. STRETCH (rank below top-lane roles "
    "he can win): research-scientist roles that require a PhD, roles asking "
    "3-4 years. Honest gaps: Kubernetes/Terraform operations, C++/Rust "
    "systems, pre-training LLMs from scratch. NOT gaps: CUDA/GPU programming "
    "(CuPy kernels on H100), LLM serving (vLLM), LLM evals/judges, agent "
    "harnesses.")

# (The pre-send lint and its patterns were retired 2026-07-15 with the memo
# drafter - they only ever policed generated memo text. The warm lane now
# hands over a contact and a dossier; the human writes the email.)


# =====================================================================
# ASYNC vLLM HELPER (same pattern as graph.py, longer generation budget)
# =====================================================================

async def query_vllm(system_prompt: str, user_prompt: str, max_tokens: int = 1200,
                     schema: dict = None, critic: bool = False) -> str:
    """
    schema: optional JSON schema for vLLM guided decoding (guided_json) -
    the model CANNOT emit malformed JSON when it's honored. If the server
    rejects the parameter (older vLLM), the call transparently retries
    unguided and the _extract_json parse ladder still applies downstream.
    critic=True routes to the second-family model when one is serving
    (VLLM_CRITIC_URL/_MODEL); otherwise it falls back to the primary, so
    callers never need to know whether tonight is a dual-model night.
    """
    url = VLLM_CRITIC_URL if (critic and VLLM_CRITIC_URL) else VLLM_URL
    model = VLLM_CRITIC_MODEL if (critic and VLLM_CRITIC_URL) else VLLM_MODEL

    async def _once(extra: dict) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            **extra,
        }
        timeout = aiohttp.ClientTimeout(total=300)
        async with _LLM_SEMAPHORE:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload) as resp:
                    data = await resp.json()
                    return data["choices"][0]["message"]["content"]

    if schema is not None:
        try:
            return await _once({"guided_json": schema})
        except Exception:
            pass  # older vLLM without guided decoding - fall through
    try:
        return await _once({})
    except Exception as e:
        return f"Error connecting to vLLM: {e}"


# JSON schemas for guided decoding (mirror the prompt-specified shapes)
_AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "organization_name": {"type": "string"},
        "bottleneck_diagnosis": {"type": "string"},
        "distribution_shift_risk": {"type": "boolean"},
        "alignment_score": {"type": "number"},
        "intervention_vector": {"type": "string"},
    },
    "required": ["organization_name", "bottleneck_diagnosis",
                 "distribution_shift_risk", "alignment_score",
                 "intervention_vector"],
}
_APP_SCHEMA = {
    "type": "object",
    "properties": {
        "note": {"type": "string"},
        "resume_bullets": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"theme": {"type": "string"},
                                     "bullet": {"type": "string"}},
                      "required": ["theme", "bullet"]},
        },
        "keywords_matched": {"type": "array", "items": {"type": "string"}},
        "keywords_missing": {"type": "array", "items": {"type": "string"}},
        "likely_interview_topics": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["note", "resume_bullets", "keywords_matched",
                 "keywords_missing", "likely_interview_topics"],
}


def _evidence_block(org: dict, n: int = 6, excerpt_chars: int = 700) -> str:
    """Evidence WITH text excerpts - the auditor and memo writer must ground
    claims in actual document content, not titles."""
    lines = []
    for e in org.get("evidence", [])[-n:]:
        lines.append(f"- [{e['source']}] ({e['date']}) {e['title']} - {e['url']}")
        excerpt = (e.get("excerpt") or "").strip()
        if excerpt:
            lines.append(f"  EXCERPT: {excerpt[:excerpt_chars]}")
    return "\n".join(lines)


# Seniority heuristics for posting ranking: an MS new grad won't clear a
# Staff/Manager screen, and 'graduate program' style roles are the archetype
# to hunt (e.g. IMC Graduate Quant Researcher at $250-300k).
#
# 2026-07-13 audit: two leaks fixed here. (1) The "TL" abbreviation (tech/team
# lead) sailed past _SENIOR_RE because the word "lead" isn't spelled out - an
# OpenAI "TL, Research Inference" (staff comp $380-555K) landed in the top-12
# for a graduating MS candidate. Added \btl\b and the Sr. abbreviation. (2)
# Interns were jammed into _SENIOR_RE only to borrow its ×0.75 penalty, but
# _score_posting checks _EARLY_RE FIRST, so a "Campus ... (Intern)" title
# matched "campus" and got the +15% EARLY boost instead - the exact reason the
# Jump campus-intern roles ranked high AND printed a contradictory "SENIOR:
# ...(Intern)" label. Interns now have their own regex and their own branch
# (checked before EARLY), so campus/graduate wording can't rescue them. The
# candidate is graduating and wants full-time; an internship is a hard demote,
# not a boost. Set JOB_SWARM_INTERN_MULT=1.0 to neutralize if that changes.
# "(?<!technical )staff": "Member of Technical Staff" is the standard
# AI-lab IC title at every level — it produced a "SENIOR: ... (New Grad)"
# card and mispenalized MTS titles ×0.75 (2026-08-25 audit).
_SENIOR_RE = re.compile(
    r"\b(senior|sr\.?|(?<!technical )staff|principal|lead|tl|manager|director|"
    r"head|vp|vice president|distinguished|supervisory)\b", re.I)
_INTERN_RE = re.compile(r"\b(intern|internship|co-?op)\b", re.I)
_EARLY_RE = re.compile(
    r"\b(graduate|new grad|entry[- ]level|junior|early[- ]career|campus|"
    r"university grad)\b", re.I)
_INTERN_MULT = float(os.environ.get("JOB_SWARM_INTERN_MULT", "0.55"))
# Wet-lab-primary titles (2026-08-24): the candidate HAS ~3 years at the
# bench (Yan lab, metabolic engineering - E. coli protein production), so
# "years of laboratory experience" reqs are MET when a computational role
# lists them - but bench-primary roles are excluded by stated preference.
# Title-only check, deliberately: posting BODIES at biotech orgs mention
# assays/bioprocess constantly, and the cosine matcher can't encode "not".
_WETLAB_RE = re.compile(
    r"\b(wet[- ]?lab|bench|cell culture|assay|fermentation|bioprocess|"
    r"upstream process|downstream process|purification|process development|"
    r"in.?vivo|histology|formulation|process engineer|validation engineer|"
    # IQ/OQ/PQ = equipment qualification (pharma manufacturing); CRA =
    # clinical site monitoring. Both bench/clinical-primary (2026-08-28:
    # AbbVie "Process Engineer II (IQ,OQ,PQ)" and "Clinical Research
    # Associate II" hit the top-12 undemoted).
    r"iq[,/]\s?oq[,/]\s?pq|clinical research associate|"
    # "Research Assistant" and microscopy titles are bench-primary in
    # practice (2026-08-29: Harvard "Research Assistant II - DNA Imaging"
    # took a top-12 slot). Bare "imaging" deliberately NOT added: ML
    # medical-imaging roles are in-scope computational work.
    r"research assistant|microscopy)\b", re.I)
_WETLAB_MULT = float(os.environ.get("JOB_SWARM_WETLAB_MULT", "0.40"))
# Federal lane (usajobs): stated 2026-08-28 preference — "cheap
# diversification only, never the day's headline"; the startup/AI-lab lane
# gets the best hours. 2026-08-29 audit: 5 of 12 top slots were federal
# with no demote encoded. Demoted, not zeroed: a closes-soon public-path
# rec still surfaces, visibly tagged FEDERAL, below the primary lane.
_FEDERAL_MULT = float(os.environ.get("JOB_SWARM_FEDERAL_MULT", "0.55"))
# Priority lane (2026-09-01): deployed / forward-deployed / solutions-style
# engineer roles at funded AI startups - the lane where "best-paying" and
# "fastest" overlap for Liam (Parallel-range pay, weeks-not-months loops,
# values shipped end-to-end systems + customer-facing delivery). Boosted, not
# gated: everything else still surfaces, but this lane wins ties and gets the
# forge slots first. Card tag PRIORITY-LANE is the visible receipt.
# 2026-09-28: widened to Liam's full TOP-lane list (research engineer, ML
# infra / inference / GPU performance, LLM evals / agents) - CUDA/GPU and
# LLM serving are on the resume now (qecdrift CuPy kernels on H100, vLLM
# pipelines), so these are lanes to push, not gaps to hide.
_PRIORITY_LANE_RE = re.compile(
    r"\b(forward[- ]deploy(?:ed|ment)|deploy(?:ed|ment) engineer|"
    r"solutions? (?:engineer|architect)|customer engineer|"
    r"field (?:application )?engineer|applied (?:ai|ml|machine learning) "
    r"(?:engineer|scientist)|ai engineer|ml engineer|machine learning engineer|"
    r"research engineer|(?:ml|machine learning|ai|gpu|model) "
    r"(?:infrastructure|infra|platform|systems|serving|performance)|"
    r"inference|gpu|llms?|evals?|evaluations?|agents?|agentic)\b", re.I)
_PRIORITY_MULT = float(os.environ.get("JOB_SWARM_PRIORITY_MULT", "1.30"))


def _score_posting(p: dict) -> float:
    """fit × repost-forensics × ghost-flags × clearance × seniority.

    NO staleness boost - 2026 red-team REFUTED it: posting age predicts
    ghost jobs, not hard-to-fill desperation. (Age IS penalized, but
    outside this function: _freshness_mult decays stale postings toward
    _FRESH_FLOOR - a decay, never a reward.) Reposts: 'revised' keeps a
    TRIMMED boost (our native-ID boards have no LinkedIn auto-renewal
    noise, but indecisive-committee risk is real); a RAISED salary remains
    the strongest tell. 'evergreen'/mill downweighted; 'churn' tagged for
    the human. PERM ads are visa-compliance (~zero external hire).
    Clearance-sponsoring postings get a small boost: US-citizen candidate,
    a fraction of the applicant pool (red-team section 2)."""
    ex = p.get("extra") or {}
    flags = set(ex.get("ghost_flags") or [])
    score = p.get("align", 0.0)
    kind = ex.get("repost_kind") or ("revised" if ex.get("repost_count") else None)
    if ex.get("repost_mill") or kind == "evergreen":
        score *= 0.60
    elif kind == "revised":
        score *= 1.0 + 0.05 * min(int(ex.get("repost_count") or 0), 2)
        if ex.get("salary_up"):
            score *= 1.10
    if ex.get("clearance_sponsor"):
        score *= 1.10
    # churn: no boost, no penalty - the tag warns the human instead
    if "evergreen_title" in flags:
        score *= 0.50
    if "perm_language" in flags:
        score *= 0.50
    if "unmaintained_45d" in flags:
        score *= 0.80
    if "wide_salary_band" in flags:
        score *= 0.90
    # Requirements never fetched (title-only doc): unknown mustn't outrank
    # verified - mild, because unknown is not bad, just unvetted.
    if ex.get("desc_unfetched"):
        score *= 0.80
    title = p.get("title") or ""
    # Intern check FIRST: campus/graduate wording must not rescue an internship
    # for a graduating full-time candidate (2026-07-13 audit).
    # 2026-09-28: interns/recruiters are hard-excluded upstream by
    # _posting_gate; the recruiter guard here only stops "Early Career Talent
    # Partner" from ever collecting the x1.15 early-career boost again.
    if _INTERN_RE.search(title):
        score *= _INTERN_MULT
    elif _EARLY_RE.search(title) and not _EXCL_RECRUITER_RE.search(title):
        score *= 1.15
    elif _SENIOR_RE.search(title):
        score *= 0.75
    # Bench-primary role: demoted (not zeroed) so a hybrid computational
    # role inside a process-dev org still surfaces, visibly tagged WET-LAB.
    if _WETLAB_RE.search(title):
        score *= _WETLAB_MULT
    if ex.get("provider") == "usajobs":
        score *= _FEDERAL_MULT
    if _PRIORITY_LANE_RE.search(title):
        score *= _PRIORITY_MULT
    # (Non-US x0.80 removed 2026-09-28: the pool is US + US-remote ONLY,
    # enforced as a hard filter by _posting_gate before scoring.)
    # Org-level ghost risk (_org_ghost_stats): most of this org's postings
    # sit open > 60 days without closing - tagged GHOST-RISK, x0.7.
    if ex.get("ghost_risk"):
        score *= _GHOST_RISK_MULT
    # Prioritized lanes (AI labs / AI infra / applied-AI+FDE / evals+agents
    # +devtools, from target_boards.json) win ties.
    if ex.get("lane") in _TOP_LANES:
        score *= _TOP_LANE_MULT
    # Clearly off-target role family (design/frontend/SEO/trading analyst/
    # quant researcher/...): demoted, not dropped.
    if _OFF_TARGET_TITLE_RE.search(title):
        score *= _OFF_TARGET_MULT
    return score


# Freshness DECAY for the breadth lane (2026-07-12 audit fix). This is NOT the
# staleness-BOOST the 2026 red-team refuted (rewarding old postings as "hard to
# fill" - refuted, age predicts ghost jobs). It is the opposite: the breadth
# lane's entire thesis is the 24-48h timing edge, and without any freshness term
# a 9-day-old outranks a same-day posting purely on cosine, so the slate recycled
# byte-for-byte night after night. A gentle monotonic decay keeps Day-1 postings
# ahead of week-old ones WITHIN the ranking, without ever boosting age. Full
# weight through the grace window, then a half-life decay with a floor (a strong
# old match still surfaces, just below an equally-strong fresh one).
_FRESH_GRACE_DAYS = float(os.environ.get("JOB_SWARM_FRESH_GRACE_DAYS", "2"))
_FRESH_HALFLIFE_DAYS = float(os.environ.get("JOB_SWARM_FRESH_HALFLIFE_DAYS", "6"))
# Floor 0.75 -> 0.45 (2026-08-25 audit): at 0.75 a 54-day-old posting kept a
# top-12 slot inside the slate's compressed score band, while the queue's own
# guidance says late applications convert near zero. At 0.45 a 50-day posting
# needs roughly double the alignment of a Day-1 posting to hold its slot.
_FRESH_FLOOR = float(os.environ.get("JOB_SWARM_FRESH_FLOOR", "0.45"))


def _freshness_mult(days_open) -> float:
    """1.0 while fresh, decaying to _FRESH_FLOOR as a posting ages. Monotone
    non-increasing in age - a decay, never an age reward."""
    try:
        d = float(days_open or 0.0)
    except (TypeError, ValueError):
        return 1.0
    if d <= _FRESH_GRACE_DAYS:
        return 1.0
    decay = 0.5 ** ((d - _FRESH_GRACE_DAYS) / max(_FRESH_HALFLIFE_DAYS, 0.1))
    return _FRESH_FLOOR + (1.0 - _FRESH_FLOOR) * decay


def _stretch_align(postings: list) -> None:
    """Restore contrast to the slate's alignment scores (2026-08-25 audit).
    The blended cosine clusters the whole nightly slate into a ~0.08-wide
    band, so a single nuisance multiplier (freshness, taste ×1.15) outweighed
    the entire fit spread and regex gate-luck decided the queue. Rank-map
    align onto [0.25, 0.95]: order within the slate is preserved, but the
    best fit now carries ~4x the weight of the worst instead of ~1.2x. The
    raw cosine survives in align_raw."""
    ranked = sorted((p for p in postings if p.get("align") is not None),
                    key=lambda p: p["align"])
    n = len(ranked)
    if n < 8:   # tiny slate: rank contrast is noise, keep raw cosines
        return
    for i, p in enumerate(ranked):
        p["align_raw"] = p["align"]
        p["align"] = 0.25 + 0.70 * (i / (n - 1))


def _load_universe_lanes(conn):
    """(centroid matrix, openness vector) from the last persisted universe
    map, or (None, None). Written by the discovery step each night."""
    raw = swarm_db.get_meta(conn, "universe_lanes")
    if not raw:
        return None, None
    try:
        lanes = json.loads(raw)
        mat = np.asarray([ln["centroid"] for ln in lanes], dtype=np.float32)
        opens = np.asarray([float(ln.get("openness") or 0.5) for ln in lanes],
                           dtype=np.float32)
        if mat.ndim != 2 or not len(mat):
            return None, None
        return mat, opens
    except Exception:
        return None, None


def _lane_openness_mult(embedding, lane_mat, lane_open) -> float:
    """×[0.75, 1.25] by the junior-openness of the posting's nearest role
    family (2026-08-25 audit: discovery computed 96%-junior-open lanes that
    never won queue slots because openness wasn't a ranking term). Neutral
    1.0 when no map is persisted yet or the embed model changed."""
    if lane_mat is None or embedding is None:
        return 1.0
    v = np.asarray(embedding, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    if not n or lane_mat.shape[1] != v.size:
        return 1.0
    sims = lane_mat @ (v / n)
    return float(0.75 + 0.5 * lane_open[int(np.argmax(sims))])


# Dedup for the direct-openings slate (2026-07-13 audit fix). The queue and the
# application forge both sort postings by score and slice the top N with NO
# collapse of duplicates, so an org that cross-posts one role per region (e.g.
# ClickHouse "AI Product Engineer - ClickStack" listed for US/UK/CA/DE/NL, and
# the US variant itself duplicated) filled 6 of 12 review slots and 5 of 8 forge
# slots with a single job the candidate is weakly matched to - crowding out
# distinct roles. Two guards: (1) collapse to one slot per (org, normalized
# title) - location suffix, seniority/intern prefix, and punctuation stripped;
# (2) a soft per-org cap so even genuinely-distinct near-identical roles from one
# org (e.g. three Jump campus variants) can't monopolize the slate. Input is
# assumed score-sorted descending, so first-seen is the best representative.
_PER_ORG_CAP = int(os.environ.get("JOB_SWARM_PER_ORG_CAP", "2"))
_LOC_SPLIT_RE = re.compile(r"\s+[-—–]\s+|\s+@\s+", re.I)
_ROLE_PREFIX_RE = re.compile(r"^\s*(?:senior|sr\.?|staff|principal|lead|tl|"
                             r"intern|internship|co-?op)\s*[:\-]\s*", re.I)


def _norm_title(title: str) -> str:
    """Normalized role key: strip a seniority/intern prefix, drop the trailing
    location segment (the LAST '-'/'—'-delimited part - location is reliably the
    tail; a mid-title specialization like 'Deep Learning' or 'Research
    Automation' is kept), lowercase, keep only alphanumerics. So the ClickHouse
    US/UK/DE/NL fan-out collapses to one key, while the three Jump campus
    variants stay distinct."""
    t = (title or "").strip()
    t = _ROLE_PREFIX_RE.sub("", t)
    parts = _LOC_SPLIT_RE.split(t)
    if len(parts) > 1:
        parts = parts[:-1]   # drop the trailing location segment only
    return re.sub(r"[^a-z0-9]+", "", " ".join(parts).lower())


def _dedupe_postings(postings: list, per_org_cap: int = _PER_ORG_CAP) -> list:
    """Collapse (org, normalized-title) duplicates and cap postings per org,
    preserving the incoming (score-sorted) order. Best representative wins.
    Second collapse key (2026-08-25 audit): an org's byte-identical posting
    BODY under different title decorations — recruiting agencies fan one JD
    across client reqs ("FDE - Zingage - NY" vs "FDE - NY" both shipped),
    and _norm_title only strips the trailing location segment."""
    seen_key, seen_body, per_org, out = set(), set(), {}, []
    for p in postings:
        org = p.get("org_key") or ""
        key = (org, _norm_title(p.get("title") or ""))
        body = re.sub(r"[^a-z0-9]+", "", (p.get("text") or "").lower())[:4000]
        body_key = (org, hashlib.sha1(body.encode()).hexdigest()) if body else None
        if key in seen_key or (body_key and body_key in seen_body):
            continue
        if per_org_cap and per_org.get(org, 0) >= per_org_cap:
            continue
        seen_key.add(key)
        if body_key:
            seen_body.add(body_key)
        per_org[org] = per_org.get(org, 0) + 1
        out.append(p)
    return out


# Hard-constraint gates (2026-07-07 matching-report edit). Cosine treats a
# posting's requirements as topic overlap; a "requires active TS/SCI" or "PhD
# required, 8+ years" line is a BINARY wall for a US-citizen MS-level early-
# career candidate, not a similarity signal. Regex-first (deterministic, no LLM
# spend): a confident hard miss multiplies the posting score down so it falls
# out of the queue, with the reason surfaced on the card. Deliberately
# conservative - only unambiguous walls fire, and "preferred"/"or equivalent"/
# "ability to obtain" phrasings are explicitly spared.
# Three shapes (2026-08-25 audit: "7 to 10+ years in FP&A", "3+ years
# building test frameworks", "5+ years in a solutions engineer role" all
# passed the old experience-word-only pattern):
#   1. a range "N-M years" / "N to M+ years" — gated on N, the low end,
#      because that's the eligibility bar ("5-8 years" admits 5),
#   2. "N years ... experience" (the original),
#   3. "N years of/in/<doing-verb> X" without the word experience.
# The verb/preposition list in shape 3 is what keeps company blurbs out:
# "For 8 years, Scale has been" and "25+ year track record" don't fire.
_YOE_RE = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:[-–—]|to)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b"
    r"|(\d{1,2})\s*(?:\+|or\s+more|plus)?\s*(?:years?|yrs?)[\s\w]{0,24}?(?:experience|exp\b)"
    r"|(\d{1,2})\s*(?:\+|or\s+more|plus)?\s*(?:years?|yrs?)\s+(?:of\s+\w|in\s+(?:an?\s+|the\s+)?\w|"
    r"as\s+(?:an?\s+)?\w|"
    r"building|shipping|supporting|developing|designing|leading|managing|"
    r"working|deploying|writing|running|operating)"
    # GAP-AUDIT 2026-09-29: label form "Experience: 5+ years" (Firecrawl x2
    # reached the queue) and "4+ years as a Software Engineer" (Anthropic
    # Beneficial Deployments, #2) matched no shape above.
    r"|\bexperience(?:\s+level)?\s*[:\-\u2013\u2014]\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b", re.I)
# Spelled-out year counts ("Two or more years...") were invisible to
# _YOE_RE, which matches digits only — HRT's AI Researcher roles topped the
# queue two nights running (2026-08-28/29) on exactly this phrasing. The
# blob is normalized word→digit before gating; the lookahead keeps the sub
# to year-adjacent mentions ("two or more years", "five plus years",
# "three (3) years") so ordinary prose numbers are untouched.
_YOE_WORDNUMS = {"one": "1", "two": "2", "three": "3", "four": "4",
                 "five": "5", "six": "6", "seven": "7", "eight": "8",
                 "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
                 "fifteen": "15", "twenty": "20"}
_YOE_WORDNUM_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"fifteen|twenty)\b(?=[\s\w()+]{0,16}?\b(?:years?|yrs?)\b)", re.I)
# Domain-qualified YoE (2026-08-29 audit): "Two or more years ... training,
# post-training, or evaluating LLMs at scale" (HRT, drafted at queue #1)
# and "2 years as a fundamental equity analyst" (Tower) both passed the
# numeric tiers — 2 yrs clears them — but the candidate's ~2 years are DoD
# data-science contracting, not these domains. When the stated years are
# explicitly IN a domain with zero professional years, even a low bar is a
# recruiter-screen wall. Checked only in the same sentence as the YoE
# mention; the reason names the domain so the human can override.
_YOE_DOMAIN_RE = re.compile(
    r"\b(?:training|post-?training|pre-?training|fine-?tuning)\b[^.]{0,40}"
    r"\b(?:llms?|large language|foundation models?)\b"
    # "LLMs at scale" REMOVED 2026-09-28: serving + evaluating LLMs at scale
    # is resume work now (nightly vLLM pipelines, judge calibration).
    # Training/pre-training LLMs stays a real gap.
    r"|\bdeep learning research\b"
    r"|\b(?:equity|credit)\s+analyst\b|\bbuy[- ]side\b|\bsell[- ]side\b"
    r"|\bmarket[- ]making\b|\btrading desk\b"
    # no trailing \b after ++: '+' is a non-word char, so \b would demand a
    # word char follow and 'C++ ' could never match
    r"|\bc\+\+(?!\w)", re.I)
_PHD_REQ_RE = re.compile(
    r"\b(ph\.?\s?d|doctorate|doctoral)\b(?![^.]{0,40}\b(?:preferred|"
    r"a plus|nice to have|or equivalent|or ms|or master)\b)", re.I)
# "Master's or PhD" / "MS or PhD" lists the PhD as an ALTERNATIVE an MS
# holder already satisfies - the lookahead above only spares mentions where
# the alternative comes AFTER the token, so these clamped ×0.20 (2026-08-24
# audit, surfaced by the Lever qualifications fix).
_PHD_SPARED_BEFORE_RE = re.compile(
    r"\b(?:master(?:'?s)?|m\.?s\.?c?|bachelor(?:'?s)?|b\.?s\.?)\b"
    r"[\s\w.,'()/-]{0,30}?\bor\s+(?:a\s+)?(?:ph\.?\s?d|doctorate|doctoral)\b",
    re.I)
_CLEAR_HELD_RE = re.compile(
    r"\b(?:active|current|existing|must\s+(?:have|possess)|maintain\s+an?)\b"
    r"[^.]{0,30}\b(clearance|ts/sci|top\s*secret|security\s+clearance)\b", re.I)
_CLEAR_OBTAIN_RE = re.compile(
    r"\b(?:ability|able|eligible|eligibility)\b[^.]{0,30}\bobtain\b[^.]{0,20}"
    r"\bclearance\b", re.I)
# Eligibility walls cosine can't see (2026-08-25 audit — a Sanofi VIE
# contract, a GS-14 req, and a students-only Zoox role all made the top
# queue). VIE = France's Volontariat International: EU/EEA citizens aged
# 18-28 only. VIE deliberately case-sensitive so prose "vie" never fires.
_VIE_RE = re.compile(r"\bVIE\b|(?i:volontariat\s+international)")
_GS_RE = re.compile(r"\bGS[-\s]?(\d{1,2})\b")
# Prerequisite phrasing ("...experience equivalent to at least the GS-13")
# names the grade BELOW the posted one — strip those mentions before the
# min-grade ladder logic so a GS-14 req doesn't read as a GS-13 entry.
_GS_PREREQ_RE = re.compile(
    r"(?:equivalent\s+to|at\s+least|year\s+at)\s+(?:at\s+least\s+)?"
    r"(?:the\s+)?GS[-\s]?\d{1,2}\b", re.I)
_STUDENT_RE = re.compile(
    r"(?<!or )\bcurrently\s+(?:pursuing|enrolled)\b|\bmust\s+be\s+enrolled\b"
    # "Current university student graduating between September 2026 - July
    # 2027" (IMC, 2026-08-28) beat both gates: "current ... student" has no
    # "currently", and the grad window's 2026 mention passed the min-year
    # rule. Enrollment-noun phrasing is its own unambiguous wall.
    r"|(?<!or )\bcurrent\s+(?:university|college|undergraduate|graduate|phd|"
    r"master'?s?)?\s*student\b",
    re.I)
# Class-year hiring cycles (2026-08-27: Voleon "Software Engineer -
# University Hire 2027" reached the top-12 and got drafted materials; the
# body's "(Graduating class of 2027)" is a wall for a May-2026 graduate).
# Captures the year from requirement-shaped graduation clauses; the wall
# fires only when EVERY captured year is later than the candidate's
# graduation year, so "class of 2026 or 2027" admits him and passes.
# "graduating BY/BEFORE <year>" is an upper bound an alumnus satisfies and
# is deliberately NOT captured. Known false negative: an explicit window
# starting after his date ("between December 2026 and June 2027") passes
# on the 2026 mention - ambiguous, left for the human.
_GRAD_CLASS_RE = re.compile(
    r"(?:graduat\w+\s+)?class\s+of\s+(20\d{2})"
    r"|graduat\w+[^.]{0,30}?\b(?:in|during)\s+(?:the\s+)?(?:\w+\s+)?(20\d{2})"
    r"|(?:expected|anticipated)\s+graduation[^.]{0,30}?(20\d{2})"
    r"|(?:university|campus|graduate)\s+hire\s*[-(]?\s*(20\d{2})",
    re.I)
_GRAD_YEAR = int(os.environ.get("JOB_SWARM_GRAD_YEAR", "2026"))


_QUOTE_TR = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'",
                           "\u201c": '"', "\u201d": '"'})


def _norm_quotes(s: str) -> str:
    """GAP-AUDIT 2026-09-29: every degree/years regex spells the apostrophe
    ASCII ("master'?s"); board text uses U+2019 ("Master\u2019s, or PhD"),
    so Cerebras 'Kernel Engineer - New Grad' clamped x0.20 as PhD-required."""
    return (s or "").translate(_QUOTE_TR)


# GAP-AUDIT 2026-09-29: ~40% of the 96 PhD clamps in the 09-29 pool were
# false: PhD under a Preferred heading (Thinking Machines x8), slash lists
# ("BS/MS/PhD"), "PhD student, or postdoc" eligibility lists (Jane Street),
# "A PhD is one signal among many" (Cognition x3).
_PHD_SLASH_RE = re.compile(
    r"\b(?:b\.?s\.?c?|m\.?s\.?c?|b\.?a|bachelor'?s?|master'?s?|undergrad\w*)"
    r"\s*(?:/|,)\s*(?:(?:m\.?s\.?c?|master'?s?)\s*(?:/|,|,?\s*or)\s*)?"
    r"ph\.?\s?d", re.I)
_PHD_NEG_NEAR_RE = re.compile(
    r"ph\.?\s?d\.?\s+(?:student|candidate)s?|postdoc|one signal|not required|"
    r"more than credentials|research master'?s or ph\.?\s?d|"
    r"undergraduate,?\s+ph\.?\s?d", re.I)


def _phd_required(blob: str) -> bool:
    if _PHD_SPARED_BEFORE_RE.search(blob) or _PHD_SLASH_RE.search(blob):
        return False
    for m in _PHD_REQ_RE.finditer(blob):
        near = blob[max(0, m.start() - 60):m.end() + 60]
        if _PHD_NEG_NEAR_RE.search(near):
            continue
        before = blob[max(0, m.start() - 700):m.start()]
        heads = list(_YOE_SOFT_HEAD_RE.finditer(before)) + list(
            re.finditer(r"we encourage you to apply if you meet some|"
                        r"strong candidates may also have|nice[- ]to[- ]have",
                        before, re.I))
        if heads:
            last = max(h.end() for h in heads)
            if not _YOE_HARD_HEAD_RE.search(before[last:]):
                continue
        return True
    return False


# GAP-AUDIT 2026-09-29: an explicit graduation WINDOW that starts after
# May 2026 ("A graduation date in Fall 2026 or Spring 2027" - Scale AI
# Public Sector New Grad, #22) passed _GRAD_CLASS_RE on its 2026 token.
_GRAD_TERM_RE = re.compile(
    r"graduat\w*[^.]{0,40}?\b(spring|summer|fall|autumn|winter|january|may|"
    r"june|august|december)\s+(20\d{2})", re.I)
_TERM_MONTH = {"spring": 5, "may": 5, "june": 6, "summer": 8, "august": 8,
               "fall": 12, "autumn": 12, "december": 12, "winter": 12,
               "january": 1}
_GRAD_MONTH = int(os.environ.get("JOB_SWARM_GRAD_MONTH", "5"))


def _grad_window_after(blob: str):
    terms = [(int(y), _TERM_MONTH[t.lower()]) for t, y in _GRAD_TERM_RE.findall(blob)]
    if terms and min(terms) > (_GRAD_YEAR, _GRAD_MONTH):
        y, mth = min(terms)
        return f"graduation window starts {y}-{mth:02d}"
    return None


def _hard_constraints(text: str, title: str) -> tuple:
    """(multiplier, reasons). multiplier<1 means a hard requirement the
    candidate cannot meet was found; reasons are shown on the card. Only
    unambiguous walls clamp - everything else passes at 1.0."""
    # Unescape defensively: entity junk in stored text broke the regexes in
    # both directions (missed 8+ YoE walls, spurious PhD clamps) before the
    # ingest-side clean; double-unescape is a no-op on clean text.
    blob = _norm_quotes(html.unescape(html.unescape(f"{title or ''}. {text or ''}")))
    blob = _YOE_WORDNUM_RE.sub(lambda m: _YOE_WORDNUMS[m.group(1).lower()],
                               blob)
    reasons = []
    mult = 1.0
    # Years of experience: take the MAX stated requirement. 8+ is a hard wall
    # for an early-career candidate; 6-7 is a strong penalty, not a zero (some
    # "6+ years" reqs still interview a strong new grad).
    yoe = []
    domain_hits = []
    for m in _YOE_RE.finditer(blob):
        nums = [int(g) for g in m.groups() if g and g.isdigit()]
        if not nums:
            continue
        # A range's LOW end is the eligibility bar ("5-8 years" admits
        # 5); the hardest bar across separate mentions still wins.
        low = min(nums)
        yoe.append(low)
        # Same-sentence domain check: the YoE mention plus its sentence
        # tail (~90 chars, cut at the first period so an unrelated
        # next-sentence skill mention can't couple to these years).
        tail = blob[m.end():m.end() + 90].split(".")[0]
        dm = _YOE_DOMAIN_RE.search(m.group(0) + tail)
        if dm:
            domain_hits.append((low, dm.group(0).strip()))
    max_yoe = max(yoe) if yoe else 0
    if domain_hits:
        n, dom = max(domain_hits)
        mult *= 0.15
        reasons.append(
            f"requires {n}+ yrs of '{dom}' - a domain with zero "
            f"professional years")
    if max_yoe >= 8:
        mult *= 0.05
        reasons.append(f"requires {max_yoe}+ years experience")
    elif max_yoe >= 6:
        mult *= 0.35
        reasons.append(f"requires {max_yoe}+ years experience")
    # 3-5 stated years: a stretch, not a wall, for a candidate with ~2 years -
    # penalized so it can't OUTRANK an equally-aligned junior-open role, but
    # surfaced rather than buried (2026-08-24 audit: a 3+-yrs customer-facing
    # architect role sat at #1 unpenalized while the brief said "apply today").
    elif max_yoe >= 3:
        mult *= 0.65
        reasons.append(f"requires {max_yoe}+ years experience (STRETCH)")
    # Active clearance ALREADY held (distinct from a sponsor who clears you,
    # and from "ability to obtain" which a US citizen can): a true wall.
    if _CLEAR_HELD_RE.search(blob) and not _CLEAR_OBTAIN_RE.search(blob):
        mult *= 0.05
        reasons.append("requires an active security clearance (not sponsored)")
    # PhD strictly required (spared when preferred / or-equivalent / or-MS,
    # in either order: "PhD or MS" and "Master's or PhD" both pass).
    if _phd_required(blob):
        mult *= 0.20
        reasons.append("PhD required")
    # VIE contract: a US citizen cannot take one at all.
    if _VIE_RE.search(blob):
        mult *= 0.05
        reasons.append("VIE contract (EU/EEA citizens 18-28 only)")
    # Federal GS ladder: applyability is set by the LOWEST grade listed (a
    # GS-12/13 ladder hires at 12). GS-14/15 require a year at the prior
    # grade — a wall; GS-13 entry is a hard stretch for MS + ~2 yrs.
    gs = [int(g) for g in _GS_RE.findall(_GS_PREREQ_RE.sub("", blob))]
    if gs:
        entry = min(gs)
        if entry >= 14:
            mult *= 0.05
            reasons.append(f"GS-{entry}: needs a year at GS-{entry - 1}")
        elif entry == 13:
            mult *= 0.35
            reasons.append("GS-13 entry grade (stretch)")
    # Students-only roles (internships/co-ops/student workers). "or
    # currently pursuing" as an alternative to a completed degree is spared.
    if _STUDENT_RE.search(blob):
        mult *= 0.05
        reasons.append("requires current student enrollment")
    # Class-year cycle later than the candidate's graduation (see
    # _GRAD_CLASS_RE): min() across mentions implements the spared
    # alternative - any admissible year in the clause lets it pass.
    grad_years = [int(y) for tup in _GRAD_CLASS_RE.findall(blob)
                  for y in tup if y]
    if grad_years and min(grad_years) > _GRAD_YEAR:
        mult *= 0.05
        reasons.append(f"class of {min(grad_years)} hiring cycle "
                       f"(candidate graduated {_GRAD_YEAR})")
    else:
        gw = _grad_window_after(blob)
        if gw:
            mult *= 0.10
            reasons.append(f"{gw} (candidate graduated {_GRAD_YEAR}-{_GRAD_MONTH:02d})")
    return mult, reasons


# Substance gate (2026-07-12 audit #2). The cosine matcher reads the candidate's
# infra NOUNS (SLURM, A100/H100, Docker, MLOps) and ranks Platform/Infra roles
# as his #1 family - while the system's OWN gap analysis says he's missing the
# CORE of those roles (Kubernetes, Terraform, CUDA/Triton kernels, C++/Rust
# systems). Those are a defensible-fit wall a research/modeling candidate gets
# screened out on, not a topic-overlap signal. This is a SOFT demote (unlike the
# binary _hard_constraints), gated on the honest-gap count the audit asked for:
# a role whose CORE stack is skills the profile lacks falls below equally-scored
# roles he can actually win. It never zeroes a role - the human still sees it,
# tagged with the gap. Deliberately narrow: plain "cuda"/"gpu"/"docker" do NOT
# fire (he has those); only kernel-authoring / IaC / systems-language cores do.
_GAP_SKILLS = (
    ("Kubernetes", re.compile(r"\b(kubernetes|k8s)\b", re.I)),
    ("Terraform/IaC", re.compile(r"\b(terraform|pulumi|cloudformation)\b", re.I)),
    # "CUDA/Triton kernels" REMOVED 2026-09-28: GPU kernel-level work is on
    # the resume (qecdrift CuPy particle filter on H100) - not a gap.
    ("C++/Rust systems", re.compile(r"(\bc\+\+\b|\brust\b|\bgolang\b)", re.I)),
    ("low-level systems", re.compile(
        r"\blow[- ]level\s+(systems?|programming)\b", re.I)),
)
_PLATFORM_TITLE_RE = re.compile(
    # Unambiguous infra words anywhere in the title ("ML Infrastructure",
    # "Inference & Platform", "SRE"), OR the "<word> engineer" contiguous forms
    # for the ambiguous words - so "Systems Engineer"/"Performance Engineer"
    # fire but a research title like "ML Research Engineer, ML Systems" does not.
    r"\b(platform|infrastructure|infra|sre|site reliability|devops)\b"
    r"|\b(systems?|reliability|performance)\s+engineer\b", re.I)


def _substance_penalty(text: str, title: str) -> tuple:
    """(multiplier, reasons). Demotes roles whose CORE requirements are skills
    the candidate does not have - the keyword-surface-vs-substance mismatch the
    2026-07-12 audit flagged. Fires on the honest-gap COUNT: >=2 core-gap skills
    anywhere, or >=1 in an explicitly Platform/Infra/Systems-titled role."""
    blob = f"{title or ''}. {text or ''}"
    hits = [name for name, rx in _GAP_SKILLS if rx.search(blob)]
    is_platform = bool(_PLATFORM_TITLE_RE.search(title or ""))
    # Fire only when the role's PURPOSE is infra: a platform/infra/systems/
    # performance TITLE (with any gap skill), OR overwhelming evidence (3+ core
    # gaps) even without such a title. A research/scientist role that merely
    # lists K8s/CUDA in nice-to-haves is NOT demoted - that would penalize the
    # candidate's strongest lane (e.g. a Research Engineer at a protein-AI lab).
    if not ((is_platform and hits) or len(hits) >= 3):
        return 1.0, []
    # 0.85 with one core miss, steeper as the gap widens (3+ misses -> 0.70).
    mult = {1: 0.85, 2: 0.80}.get(len(hits), 0.70)
    reason = "core stack you lack: " + ", ".join(hits[:3])
    if len(hits) > 3:
        reason += f" (+{len(hits) - 3})"
    return mult, [reason]


def _lca_demand_boost(conn, org_key: str) -> float:
    """H-1B LCA filings as a DEMAND signal, not just a salary prior: an
    employer repeatedly attesting wages for stat/ML titles demonstrably
    hires this role and can't fill it domestically. Small multiplicative
    boost, log-damped (n=10 -> ~1.06×, n=100 -> ~1.12×, capped ~1.12×)."""
    prior = swarm_db.salary_prior(conn, org_key)
    if not prior:
        return 1.0
    return 1.0 + 0.06 * min(float(np.log10(1 + prior[1])), 2.0)

# =====================================================================
# RANK FIXES (2026-09-28) - hard gates BEFORE scoring / top-30 / drafts
# =====================================================================
# The 2026-09-28 audit graded 8 nights of queue: ~60% of top-12 slots were
# unusable (non-US, bench, senior/manager, recruiter, fellowships, trading-
# desk junk) because every one of those was a score MULTIPLIER, and the LLM
# re-rank then shuffled the survivors against the score. Liam's binding
# decisions (2026-09-28) turn them into deterministic gates applied to the
# posting pool before anything is scored, drafted or re-ranked:
#   - US + US-remote ONLY; unknown location is NOT US (positive detector).
#   - senior/staff/principal/lead/manager/director/head/VP, intern/co-op,
#     recruiter/talent, sales/account-exec titles: excluded.
#   - bench/wet-lab (title, or >=2 bench-duty signals in a non-computational
#     posting body): excluded.
#   - >=5 required years: excluded; 3-4 years: STRETCH tag.
#   - liveness: seen in the latest successful fetch of its board (~36h).
#   - ghost hygiene: org-level GHOST-RISK (x0.7); > 45 days since the
#     provider's publish date: out of the daily lane.
#   - fellowships / residencies / short contracts: out of the daily queue,
#     into the weekly PROGRAMS_WEEKLY.md digest.
#   - lanes: trading desks outside the ML-quant allowlist and big-pharma /
#     wet-lab biopharma boards dropped; bio-ML, quantum and quant-ML orgs
#     narrowed to computational / QEC-software / ML-GPU-infra titles.
# Every knob is an env var so a night can be re-run without a code edit.

# ---- 1. US-only positive location detector --------------------------------
_US_STATE_NAMES = (
    "alabama|alaska|arizona|arkansas|california|colorado|connecticut|"
    "delaware|florida|hawaii|idaho|illinois|indiana|iowa|kansas|kentucky|"
    "louisiana|maine|maryland|massachusetts|michigan|minnesota|mississippi|"
    "missouri|montana|nebraska|nevada|new hampshire|new jersey|new mexico|"
    "new york|north carolina|north dakota|ohio|oklahoma|oregon|pennsylvania|"
    "rhode island|south carolina|south dakota|tennessee|texas|utah|vermont|"
    "virginia|washington|west virginia|wisconsin|wyoming|district of columbia")
# Major US cities / metros. Deliberately OMITTED because they collide with
# non-US places: Cambridge (UK), Birmingham (UK), Richmond (BC), Vancouver
# (BC), London (ON), Paris, Portland is kept (both US), Georgia (country)
# only via the state list where a US city/state usually co-occurs.
_US_CITIES = (
    "san francisco|sf bay area|bay area|south san francisco|palo alto|"
    "mountain view|menlo park|redwood city|san mateo|san jose|sunnyvale|"
    "santa clara|cupertino|oakland|berkeley|emeryville|fremont|los angeles|"
    "santa monica|culver city|pasadena|san diego|sacramento|seattle|"
    "bellevue|redmond|kirkland|portland|new york|nyc|manhattan|brooklyn|"
    "jersey city|hoboken|princeton|boston|somerville|waltham|"
    "chicago|evanston|austin|dallas|plano|houston|san antonio|"
    "denver|boulder|salt lake city|lehi|phoenix|tempe|scottsdale|atlanta|"
    "miami|tampa|orlando|raleigh|chapel hill|research triangle|"
    "charlotte|nashville|pittsburgh|philadelphia|baltimore|arlington|"
    "reston|mclean|herndon|bethesda|rockville|washington,? d\\.?c|"
    "minneapolis|st\\.? paul|detroit|ann arbor|columbus|cleveland|cincinnati|"
    "madison|milwaukee|indianapolis|st\\.? louis|kansas city|omaha|"
    "albuquerque|los alamos|livermore|oak ridge|knoxville|huntsville|"
    "richland|lemont|honolulu|anchorage|las vegas|reno|"
    "new haven|providence|athens, ga|north chicago|pearl river|"
    "worcester, ma|san luis obispo|san fransisco|fort worth|tarrytown|"
    "sleepy hollow|east hanover|vancouver, wa|london, ky|paris, tx")
_US_STRONG_RE = re.compile(
    r"\b(?:united states(?: of america)?|u\.s\.a?\.?|usa|"
    r"us[- ](?:remote|based|only)|remote[- ,(]+us\b|"
    + _US_STATE_NAMES + "|" + _US_CITIES + r")(?![\w])", re.I)
# Case-SENSITIVE "US" token (the lowercase word "us" is English prose) plus
# the Workday ", us" country-code tail (AbbVie "North Chicago, us").
_US_TOKEN_RE = re.compile(
    r"(?<![\w.])US(?![\w])|,\s*us\s*$|(?i:\bsf\b)|\bNY\b")
# (bare "DC" is NOT a US token on its own: "Bogota D.C. / DC / Colombia".
# "Washington, DC" still passes via the state-code rule.)
_US_STATE_CODE_RE = re.compile(
    r"(?:,|\s-|\s)\s*(AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|"
    r"LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|"
    r"SD|TN|TX|UT|VT|VA|WA|WV|WI|WY)(?![\w])")
# Non-US places: veto a same-segment state code ("Toronto, ON" never hits;
# "Toronto, CA" / "Bangalore, IN" must not read as California / Indiana).
_NON_US_RE = re.compile(
    r"\b(?:canada|toronto|montreal|montr[eé]al|ottawa|vancouver|calgary|"
    r"waterloo|ontario|quebec|british columbia|alberta|(?<!new )mexico|"
    r"brasil|brazil|florian[oó]polis|s[aã]o paulo|remoto|argentina|chile|"
    r"colombia|india|gift city|gujarat|ahmedabad|bangalore|bengaluru|"
    r"hyderabad|mumbai|pune|chennai|gurgaon|gurugram|noida|delhi|"
    r"united kingdom|\buk\b|england|london|scotland|edinburgh|ireland|"
    r"dublin|limerick|cork|germany|berlin|munich|m[uü]nchen|hamburg|france|"
    r"paris|nice|lyon|netherlands|amsterdam|switzerland|z[uü]rich|zug|"
    r"geneva|basel|sweden|stockholm|denmark|copenhagen|norway|oslo|finland|"
    r"helsinki|spain|madrid|barcelona|italy|milan|rome|austria|vienna|"
    r"belgium|brussels|poland|warsaw|krak[oó]w|portugal|lisbon|czech|"
    r"prague|luxembourg|europe|emea|apac|latam|latin america|middle east|"
    r"dubai|abu dhabi|uae|saudi|qatar|israel|tel aviv|singapore|hong kong|"
    r"japan|tokyo|china|shanghai|beijing|shenzhen|korea|seoul|taiwan|taipei|"
    r"australia|sydney|melbourne|new zealand|auckland|philippines|manila|"
    r"indonesia|vietnam|thailand|malaysia|nigeria|lagos|kenya|nairobi|"
    r"south africa|egypt|turkey|istanbul|ukraine|romania|bulgaria|serbia|"
    r"estonia|lithuania|latvia|greece|athens(?!, ga))\b", re.I)
_REMOTEISH_RE = re.compile(
    r"\b(?:remote|anywhere|distributed|work from home|wfh|north america|"
    r"americas|global|worldwide|hybrid|multiple locations|\d+ locations)\b",
    re.I)
# US-only language in a posting BODY - only consulted when the location
# field is bare remote / unknown. Strict phrasings only: "remote (US)",
# "must be based in the US", "US-based", "authorized to work in the US",
# "US time zones", a US base-pay range.
_US_BODY_RE = re.compile(
    r"\bremote\b[^.\n]{0,25}\b(?:US|U\.S\.|USA|United States)\b"
    r"|\b(?:US|U\.S\.|USA|United States)[- ](?:based|only|remote)\b"
    r"|\b(?:based|located|reside|residing|live|living|work)\s+(?:anywhere\s+)?"
    r"(?:in|within|from)\s+(?:the\s+)?(?:continental\s+|contiguous\s+)?"
    r"(?:US|U\.S\.|USA|United States)\b"
    r"|\bauthori[sz]ed to work in the (?:US|U\.S\.|United States)\b"
    r"|\b(?:US|U\.S\.) (?:time ?zones?|business hours|citizens? only)\b"
    r"|\b(?:US|U\.S\.) (?:base )?(?:salary|pay|compensation) range\b"
    r"|\bUnited States (?:base )?(?:salary|pay|compensation) range\b")
_US_BODY_NEG_RE = re.compile(
    r"\b(?:anywhere in the world|worldwide|work from anywhere|any time ?zone|"
    r"emea|latam|apac|europe(?:an)? time ?zones?|india|brazil|brasil)\b",
    re.I)
_LOC_SPLIT_SEG_RE = re.compile(r"\s*(?:;|\||/|\bor\b|\band\b|\n|·)\s*", re.I)


def _us_segment(seg: str, allow_code: bool = True) -> bool:
    """One location segment names a US place. allow_code=False for comma
    sub-pieces: a bare state code is only trusted with its city in view
    ("Toronto, CA" / "Bangalore, IN" are vetoed by the city)."""
    if not seg or not seg.strip():
        return False
    if _US_STRONG_RE.search(seg) or _US_TOKEN_RE.search(seg):
        # a strong US token wins even alongside a non-US one in the SAME
        # segment only when the non-US token is not a country/city that
        # shares the name (e.g. "Athens, GA" vs "Athens"): handled by the
        # lookaheads in _NON_US_RE.
        return True
    if allow_code and _US_STATE_CODE_RE.search(seg) \
            and not _NON_US_RE.search(seg):
        return True
    return False


def _us_location(loc, title: str = "", text: str = "") -> tuple:
    """(is_us, how). Positive US detection - unknown is NOT US (Liam,
    2026-09-28). A multi-location posting passes when ANY segment is a US
    place. A bare remote / unknown location passes only when the posting
    title carries a US place or the body carries strict US-only language.
    how: 'loc' | 'title' | 'body' | 'non-us' | 'unknown'."""
    s = str(loc or "").strip()
    segs = [x for x in _LOC_SPLIT_SEG_RE.split(s) if x and x.strip()] if s else []
    # Also try comma-level pieces: "Remote, SF, NYC" / "NYC, Remote".
    subs = [y for x in segs if "," in x for y in x.split(",") if y.strip()]
    if s and (_us_segment(s) or any(_us_segment(x) for x in segs)
              or any(_us_segment(y, allow_code=False) for y in subs)):
        return True, "loc"
    named_non_us = bool(s and _NON_US_RE.search(s))
    ambiguous = (not s) or (not named_non_us) or bool(_REMOTEISH_RE.search(s))
    if named_non_us and not _REMOTEISH_RE.search(s):
        return False, "non-us"
    if not ambiguous:
        return False, "non-us"
    # Title location tail ("Research Engineer - New York") - only when the
    # location field itself names no non-US place.
    t = title or ""
    if not named_non_us and t:
        tail = " ".join(_LOC_SPLIT_RE.split(t)[1:]) or ""
        if tail and (_us_segment(tail) or any(
                _us_segment(y, allow_code=False) for y in tail.split(","))):
            return True, "title"
    if text and not named_non_us:
        blob = html.unescape(text)
        if _US_BODY_RE.search(blob) and not _US_BODY_NEG_RE.search(blob):
            return True, "body"
    return False, ("non-us" if named_non_us else "unknown")


# ---- 2. Title / body exclusions --------------------------------------------
_EXCL_SENIOR_RE = re.compile(
    r"\b(senior|s[eê]nior|sr\.?|(?<!technical )(?<!technical-)staff|"
    r"principal|lead|leader|tl|tlm|manager|mgr|director|head|vp|svp|evp|"
    r"chair|chairman|chairperson|"
    r"vice president|distinguished|supervisory|supervisor|chief|"
    r"president|partner(?=\s*[-,(]|\s*$))\b", re.I)
# GAP-AUDIT 2026-09-29: seniority stated only in the BODY (Vapi "MTS,
# Agentic Release Engineer": "We need a senior/staff engineer to ...").
# Deliberately narrow: first-person hiring statements only, never "work
# with senior engineers".
_BODY_SENIOR_RE = re.compile(
    r"\b(?:we(?:'re| are)?\s+(?:looking for|seeking|hiring)|we need|this is)\s+"
    r"(?:an?\s+)?(?:experienced\s+)?(?:senior|staff|principal|lead)"
    r"(?:\s*/\s*(?:senior|staff|principal|lead))?[\s-]+(?:\w+\s+){0,3}?"
    r"(?:engineer|scientist|researcher|developer|architect|level)", re.I)
_EXCL_INTERN_RE = re.compile(
    r"\b(intern|interns|internship|internships|co-?op|apprentice|"
    r"apprenticeship|werkstudent|working student|student (?:researcher|"
    r"worker|assistant|engineer)|summer (?:analyst|associate|student))\b",
    re.I)
_EXCL_RECRUITER_RE = re.compile(
    r"\b(recruit\w*|talent (?:partner|acquisition|sourcer|scout|engineer|"
    r"lead|coordinator|advisor)|sourcer|sourcing (?:specialist|partner|lead)|"
    r"people partner|people operations|hr business partner|human resources|"
    r"headhunter)\b", re.I)
_EXCL_SALES_RE = re.compile(
    r"(?<!pre-)(?<!pre )\bsales\b(?!\s+engineer)|\b(account executive|"
    r"account manager|account director|business development|bdr|sdr|"
    r"customer success manager|growth marketer|seo)\b", re.I)
# GTM / marketing words exclude only NON-engineering titles: "Forward
# Deployed Engineer, GTM" (Notion) and "Software Engineer, Backend,
# Marketing Product" (Ramp) are engineering roles.
_EXCL_MARKETING_RE = re.compile(
    r"\b(gtm|go[- ]to[- ]market|marketing)\b", re.I)
_ENG_NOUN_RE = re.compile(
    r"\b(engineer|engineering|developer|scientist|architect)\b", re.I)
# Bench-primary TITLES. The first group always means bench/clinical/
# manufacturing work; the second only when the title carries no
# computational term ("Associate Scientist, Machine Learning" survives).
_BENCH_TITLE_HARD_RE = re.compile(
    r"\b(wet[- ]?lab|bench|cell culture|fermentation|bioprocess|"
    r"upstream process|downstream process|purification|process development|"
    r"in.?vivo|histology|formulation|process engineer|validation engineer|"
    r"iq[,/]\s?oq[,/]\s?pq|clinical research associate|research assistant|"
    r"microscopy|lab(?:oratory)? (?:technician|tech|associate|assistant|"
    r"manager|operations|coordinator)|technician|vivarium|animal care|"
    r"sample (?:logistics|management)|reagent|process scientist|"
    r"manufacturing (?:associate|technician|scientist)|qc analyst|"
    r"quality control analyst|"
    # 2026-09-28 review: VA "Clinical Laboratory Scientist" (x15) leaked -
    # hospital bench work with no computational term and a thin body.
    r"clinical lab(?:oratory)? scientist|medical lab(?:oratory)? "
    r"(?:scientist|technologist|technician)|medical technologist|"
    r"phlebotom\w*|histotechn\w*|cytotechn\w*)\b", re.I)
_BENCH_TITLE_SOFT_RE = re.compile(
    r"\b(associate scientist|research associate|scientist\s*(?:i{1,3}|iv|"
    r"[1-4])|research scientist\s*(?:i{1,3}|iv|[1-4])|biologist|chemist|"
    r"assay|cell biology|molecular biology|vaccines?|antibody|protein "
    r"(?:production|purification|expression|engineering)|in vitro|gene "
    r"editing|cloning|clinical (?:scientist|research|trial))\b", re.I)
_COMP_TITLE_RE = re.compile(
    r"\b(computational|machine learning|ml|ai|data|software|bioinformatic\w*|"
    r"biostatistic\w*|dry[- ]lab|"
    r"informatics|algorithms?|statistic\w*|modell?ing|models?|platform|"
    r"infrastructure|deep learning|llms?|compute|in silico|quantitative|"
    r"developer|research engineer|inference|gpu|systems engineer|"
    r"forward[- ]deployed|mle|analytics|automation engineer)\b", re.I)
# Bench DUTIES in a posting body (distinct-pattern count). Only consulted
# when the title is not computational, and needs >= 2 distinct signals, so
# an ML role that "partners with wet-lab teams on assay data" survives.
_BENCH_BODY_RES = [re.compile(p, re.I) for p in (
    r"\bwet[- ]lab\b",
    r"\b(?:cell|tissue|mammalian|bacterial) cultures?\b|\bcell lines?\b",
    r"\baseptic",
    r"\bpipett",
    r"\b(?:rt-?|q)?pcr\b",
    r"\bflow cytometry\b|\bfacs\b",
    r"\bwestern blots?\b|\belisa\b",
    r"\bassay development\b|\bcell-based assays\b|\b(?:perform|execut|"
    r"run|troubleshoot)\w*\s+(?:[\w-]+\s+){0,3}assays\b",
    r"\b(?:plasmid|molecular) cloning\b|\bmolecular biology techniques\b",
    r"\blaboratory (?:equipment|operations|notebooks?|environment|supplies|"
    r"activities|work)\b|\bhands-on (?:lab|laboratory)\b|\blab[- ]based\b|"
    r"\bat the bench\b|\bbench(?:[- ]?top)? (?:work|experiments|science)\b",
    r"\bin vivo\b|\brodents?\b|\banimal (?:models|studies|handling)\b",
    r"\b(?:perform|execute|conduct)\w*\s+(?:[\w-]+\s+){0,2}experiments\b",
    r"\bsample (?:preparation|receipt|storage)\b|\baliquot",
    r"\bc?gmp\b|\bglp\b|\bgood laboratory practice\b",
    r"\bbsl-?[123]\b|\bbiosafety\b",
    r"\bngs (?:library|protocols?|methods)\b|\blibrary prep",
    r"\breagents?\b",
    r"\bprotocols?\b[^.]{0,40}\b(?:lab|bench|experiment|ngs|sample)\w*",
)]
_BENCH_BODY_MIN = int(os.environ.get("JOB_SWARM_BENCH_BODY_MIN", "2"))
# Years-of-experience gates (Liam 2026-09-28): >= 5 required -> excluded;
# 3-4 -> STRETCH tag (the x0.65 in _hard_constraints still applies).
_YOE_EXCLUDE_MIN = int(os.environ.get("JOB_SWARM_YOE_EXCLUDE_MIN", "5"))
_YOE_STRETCH_MIN = int(os.environ.get("JOB_SWARM_YOE_STRETCH_MIN", "3"))
_YOE_SOFT_RE = re.compile(
    r"\b(preferred|nice[- ]to[- ]have|a plus|bonus|ideally|desirable|"
    r"not required|is a plus|would be great)\b", re.I)
_YOE_ALT_RE = re.compile(
    r"\b(?:master'?s?|m\.?s\.?c?|ms|ph\.?\s?d|doctorate|graduate degree|"
    r"advanced degree|bachelor'?s?|b\.?s\.?|ba)\b", re.I)
# A "Preferred / Nice to have / Bonus" HEADING shortly before the mention.
_YOE_SOFT_HEAD_RE = re.compile(
    r"\b(?:preferred|desired|bonus)\s+(?:qualifications|skills|experience|"
    r"requirements)\b|\b(?:nice[- ]to[- ]haves?|bonus points|pluses)\b"
    r"|\b(?:preferred|bonus)\s*:", re.I)
_YOE_HARD_HEAD_RE = re.compile(
    r"\b(?:required|minimum|basic|must[- ]haves?|requirements)\b", re.I)
_SENT_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+|\n+|\s[•·▪●]\s|\s-\s(?=[A-Z])")


def _required_yoe(text: str, title: str = "") -> tuple:
    """(hard_years, soft_years) required by the posting. Per YoE mention: it
    is SOFT when 'preferred / a plus / nice to have / ideally' follows it in
    its clause, or a Preferred/Bonus heading precedes it with no Required/
    Minimum heading in between. Degree alternatives ("BS + 5 years or MS +
    3 years"): when >= 2 mentions in a sentence each sit right after a degree
    word, the MINIMUM of those counts (his MS bar). Overall = max. Reuses the
    _YOE_RE shapes and the word->digit normalizer."""
    blob = _norm_quotes(html.unescape(html.unescape(f"{title or ''}. {text or ''}")))
    blob = _YOE_WORDNUM_RE.sub(lambda m: _YOE_WORDNUMS[m.group(1).lower()], blob)
    hard, soft = 0, 0
    for sent in _SENT_SPLIT_RE.split(blob):
        hard_vals, soft_vals, degree_vals = [], [], []
        prev_end = 0
        for m in _YOE_RE.finditer(sent):
            nums = [int(g) for g in m.groups() if g and g.isdigit()]
            # >= 15 is company prose ("20 years of muscle memory"), never an
            # early-career eligibility bar (review 2026-09-28: Origamics).
            if not nums or min(nums) >= 15:
                continue
            # Degree-alternative window: only text since the PREVIOUS
            # mention, so "Bachelor's and 6+ years, 2+ years in ML" can't
            # borrow the first mention's degree and read as an alternative
            # (review 2026-09-28: min() turned a 6-year req into 2).
            deg_win = sent[max(prev_end, m.start() - 120):m.start()]
            prev_end = m.end()
            low = min(nums)
            after = sent[m.end():m.end() + 100].split(".")[0]
            before = sent[max(0, m.start() - 200):m.start()]
            heads = list(_YOE_SOFT_HEAD_RE.finditer(before))
            head = heads[-1] if heads else None
            # "5+ years ..., PhD preferred": the 'preferred' belongs to the
            # degree named before it, not to the years (review 2026-09-28).
            sm = _YOE_SOFT_RE.search(after)
            if sm and re.search(r"\b(?:ph\.?\s?d|doctorate|master'?s?|"
                                r"bachelor'?s?|degree)\b",
                                after[:sm.start()], re.I):
                sm = None
            is_soft = bool(sm) or bool(
                head and not _YOE_HARD_HEAD_RE.search(before[head.end():]))
            if is_soft:
                soft_vals.append(low)
                continue
            if _YOE_ALT_RE.search(deg_win):
                degree_vals.append(low)
            else:
                hard_vals.append(low)
        if len(degree_vals) >= 2:
            hard_vals.append(min(degree_vals))
        else:
            hard_vals += degree_vals
        if hard_vals:
            hard = max(hard, max(hard_vals))
        if soft_vals:
            soft = max(soft, max(soft_vals))
    return hard, soft


def _bench_signals(text: str) -> int:
    t = html.unescape(text or "")
    return sum(1 for rx in _BENCH_BODY_RES if rx.search(t))


def _is_bench(title: str, text: str) -> bool:
    t = title or ""
    if _BENCH_TITLE_HARD_RE.search(t):
        return True
    comp = bool(_COMP_TITLE_RE.search(t))
    if _BENCH_TITLE_SOFT_RE.search(t) and not comp:
        return True
    return (not comp) and _bench_signals(text) >= _BENCH_BODY_MIN


# ---- 5. Programs lane (fellowships / residencies / short contracts) --------
_PROGRAM_TITLE_RE = re.compile(
    r"(?<!technical )(?<!distinguished )\b(fellow|fellows|fellowship|"
    r"fellowships|residency|in[- ]residence|"
    r"(?:ai|ml|research|machine learning|scientist)[- ](?:research[- ])?"
    r"residents?|scholars?(?: program)?|post[- ]?(?:bac|bacc|baccalaureate|"
    r"master'?s|graduate) (?:research )?(?:associate|fellow|program|"
    r"appointment))\b"
    r"|(?<!smart )\bcontract(?:or)?\b(?![- ]to[- ]hire)(?!s?\s+(?:management|"
    r"manager|attorney|lawyer|counsel|specialist|analyst|administrator))"
    r"|\btemp(?:orary)?\b(?!\s+to\s+perm)", re.I)
_PROGRAM_BODY_RE = re.compile(
    r"\b(?:1[0-6]|[4-9])\s*(?:-|–|to)\s*(?:1[0-6]|[4-9])[- ]?weeks?\b"
    r"[^.]{0,30}\b(?:contract|fellowship|residency|engagement|term|"
    r"appointment|program)\b"
    r"|\b(?:1[0-6]|[4-9])[- ]weeks?\s+(?:paid\s+)?(?:contract|fellowship|"
    r"residency|engagement|appointment)\b"
    r"|\b(?:[2-6])[- ]month\s+(?:paid\s+)?(?:contract|fellowship|residency|"
    r"engagement|appointment)\b", re.I)


_PROGRAM_CORE_RE = re.compile(
    r"\b(fellow|fellows|fellowship|residency|in[- ]residence|residents?|"
    r"scholars?)\b", re.I)


def _is_program(title: str, text: str = "") -> bool:
    if _PROGRAM_TITLE_RE.search(title or ""):
        return True
    return bool(_PROGRAM_BODY_RE.search(html.unescape(text or "")[:6000]))


# ---- Lanes (target_boards.json, with a built-in fallback) ------------------
_TOP_LANES = {"ai_lab", "ai_infra", "applied_ai", "devtools_eval"}
_TOP_LANE_MULT = float(os.environ.get("JOB_SWARM_TOP_LANE_MULT", "1.10"))
_OFF_TARGET_MULT = float(os.environ.get("JOB_SWARM_OFF_TARGET_MULT", "0.60"))
_OFF_TARGET_TITLE_RE = re.compile(
    r"\b(design engineer|product designer|designer|front[- ]?end|ui engineer|"
    r"ux|content|copywriter|legal|counsel|attorney|paralegal|accountant|"
    r"accounting|payroll|executive assistant|office manager|facilities|"
    r"mechanical engineer|electrical engineer|hardware engineer|data center|"
    r"it (?:support|systems)|help ?desk|warehouse|trader|trading analyst|"
    r"quantitative researcher|quant researcher|coordinator|administrator|"
    r"librarian|network engineer|support engineer|procurement|actuarial|"
    r"martech|recruiting|operations associate|marketing engineer|"
    r"gtm engineer|growth engineer)\b", re.I)
# Fallbacks used only when target_boards.json is absent.
_FALLBACK_QUANT_ML = {"janestreet", "wehrtyou", "hudsonrivertrading", "hrt",
                      "twosigma", "citadelsecurities", "deshaw", "voleon"}
_FALLBACK_TRADING_RE = re.compile(
    r"^(?:3redpartners|akunacapital|b2c2|belvederetrading|castletontower|"
    r"castleton\w*|drw\w*|flowtraders|genevatrading|gsrmarkets|imc\w*|"
    r"jumptrading\w*|keyrock|oldmissioncapital|optiver\w*|pdtpartners|"
    r"point72|quadraturecapital|quberesearch\w*|radixuniversity|radixtrading|"
    r"schonfeld|squarepointcapital|towerresearchcapital|transmarketgroup|"
    r"valkyrietrading|virtu\w*|xtxmarkets\w*|susquehanna\w*|sig|"
    r"citadel(?!securities)\w*|millennium\w*)$")
_FALLBACK_PHARMA_RE = re.compile(
    r"^(?:abbvie|amgen|astrazeneca|bristolmyerssquibb|bms|gilead|msd|merck|"
    r"novartis|pfizer|regeneron|sanofi|gsk|glaxosmithkline|lilly|elililly|"
    r"johnsonandjohnson|jnj|janssen|roche|genentech|takeda|bayer|biogen|"
    r"vertexpharmaceuticals|modernatx|moderna|alnylampharmaceuticals|"
    r"novonordisk)$")
_FALLBACK_LANES = {
    "bio_ml": {"achira", "chaidiscovery", "czbiohub", "profluent", "iambic",
               "latentlabs", "xairatherapeutics", "insitro", "isomorphiclabs",
               "generatebiomedicines", "recursionpharmaceuticals",
               "manifoldbio", "lilasciences", "absci", "inceptive"},
    "quantum": {"atomcomputing", "ionq", "psiquantum", "quera", "riverlane",
                "qctrl", "rigetti", "sandboxaq", "quantinuum", "infleqtion"},
}
_QUANT_ML_TITLE_RE = re.compile(
    r"\b(machine learning|ml|ai|deep learning|gpu|inference|hpc|llms?|"
    r"research engineer|ml infrastructure|training infrastructure)\b", re.I)
_QUANTUM_TITLE_RE = re.compile(
    r"\b(software|qec|error[- ]correct\w*|decod\w*|compiler|algorithms?|"
    r"machine learning|ml|ai|data|simulation|gpu|hpc|computational|"
    r"research engineer|calibration software|control software)\b", re.I)
# Only Liam's binding drops + wrong-company boards: "smartrecruiters board
# off-lane" must NOT read as a recruiter drop (Harvard CPL, an 'apply').
_DROP_REASON_RE = re.compile(
    r"trading desk|big-pharma|biopharma|wet-lab|\bgig\b|slug collision|"
    r"\brecruiting platform|recruitment agency|staffing agency|"
    r"ghost-job", re.I)
_TARGET_BOARDS_CACHE: dict = {}


def _target_boards_path() -> str:
    return os.environ.get("JOB_SWARM_TARGET_BOARDS") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "target_boards.json")


def _load_target_boards(path: str = None) -> dict:
    """{'lane': {org_key: lane}, 'drop': {org_key: reason}, 'programs': [...],
    'present': bool}. Missing / unreadable file -> built-in fallbacks
    (present=False). Cached per path+mtime."""
    path = path or _target_boards_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None
    key = (path, mtime)
    if key in _TARGET_BOARDS_CACHE:
        return _TARGET_BOARDS_CACHE[key]
    out = {"lane": {}, "drop": {}, "programs": [], "present": False}
    if mtime is not None:
        try:
            with open(path) as f:
                tb = json.load(f)
            for b in tb.get("boards") or []:
                if b.get("org_key") and b.get("lane"):
                    out["lane"][b["org_key"]] = b["lane"]
            for d in tb.get("drop") or []:
                if d.get("org_key") and _DROP_REASON_RE.search(d.get("reason") or ""):
                    # a board kept elsewhere under the same org_key wins
                    if d["org_key"] not in out["lane"]:
                        out["drop"][d["org_key"]] = d.get("reason") or "dropped"
            out["programs"] = [p for p in (tb.get("programs") or [])
                               if isinstance(p, dict)]
            out["present"] = True
        except (OSError, ValueError) as e:
            print(f"WARN [Boards] {path} unreadable ({e}) - fallback lanes")
    if not out["present"]:
        for lane, keys in _FALLBACK_LANES.items():
            for k in keys:
                out["lane"][k] = lane
        for k in _FALLBACK_QUANT_ML:
            out["lane"][k] = "quant_ml"
    _TARGET_BOARDS_CACHE.clear()
    _TARGET_BOARDS_CACHE[key] = out
    return out


def _lane_exclusion(org_key: str, title: str, text: str, boards: dict):
    """Liam's lane decisions. -> (reason or None, lane or None)."""
    ok = org_key or ""
    lane = boards["lane"].get(ok)
    if ok in boards["drop"]:
        return "lane:dropped-board", lane
    # Binding drops apply whether or not the board file lists the org
    # (AbbVie is big pharma but its drop entry is a smartrecruiters board).
    if _FALLBACK_TRADING_RE.match(ok) and ok not in _FALLBACK_QUANT_ML \
            and lane != "quant_ml":
        return "lane:trading-desk", lane
    if _FALLBACK_PHARMA_RE.match(ok) and lane not in ("bio_ml",):
        return "lane:big-pharma", lane
    t = title or ""
    if lane == "quant_ml" and not _QUANT_ML_TITLE_RE.search(t):
        return "lane:quant-non-ml", lane
    if lane == "quantum" and not _QUANTUM_TITLE_RE.search(t):
        return "lane:quantum-non-software", lane
    if lane == "bio_ml" and not _COMP_TITLE_RE.search(t) \
            and _bench_signals(text) > 0:
        return "lane:bio-non-computational", lane
    return None, lane


def _posting_gate(p: dict, text: str, boards: dict = None) -> dict:
    """The deterministic gate chain for ONE posting (pure; unit-tested).
    -> {'keep': bool, 'reason': str|None, 'program': bool, 'tags': [...],
        'lane': str|None, 'geo': how}. Order matters only for the reported
    reason: geography first (the widest net), then role-type walls."""
    boards = boards if boards is not None else _load_target_boards()
    ex = p.get("extra") or {}
    title = p.get("title") or ""
    res = {"keep": False, "reason": None, "program": False, "tags": [],
           "lane": None, "geo": None}
    is_us, how = _us_location(ex.get("location"), title, text)
    # USAJOBS announcements are US federal jobs: "Multiple Locations" /
    # "Anywhere in the U.S." is US, not unknown (review 2026-09-28: TTS AI
    # Software Engineer, NSA, USDA data scientists were dropped). A named
    # overseas duty station ("Ramstein AB, Germany") still reads non-US.
    if not is_us and how == "unknown" and p.get("source") == "usajobs":
        is_us, how = True, "usajobs"
    res["geo"] = how
    if not is_us:
        res["reason"] = f"geo:{how}"
        return res
    if _EXCL_RECRUITER_RE.search(title):
        res["reason"] = "recruiter"
        return res
    if _EXCL_SALES_RE.search(title) or (
            _EXCL_MARKETING_RE.search(title) and not _ENG_NOUN_RE.search(title)):
        res["reason"] = "sales"
        return res
    if _EXCL_SENIOR_RE.search(title):
        res["reason"] = "seniority-title"
        return res
    if _BODY_SENIOR_RE.search(_norm_quotes(text or "")[:6000]):
        res["reason"] = "seniority-body"
        return res
    if _is_bench(title, text):
        res["reason"] = "bench"
        return res
    lane_reason, lane = _lane_exclusion(p.get("org_key"), title, text, boards)
    res["lane"] = lane
    if lane_reason:
        res["reason"] = lane_reason
        return res
    # Programs are routed (weekly digest) before the intern / YoE walls:
    # a fellowship that says "research intern" is still a program listing -
    # but a "Contract Student Worker" is a student job, not a program.
    if _EXCL_INTERN_RE.search(title) and not _PROGRAM_CORE_RE.search(title):
        res["reason"] = "intern"
        return res
    if _is_program(title, text):
        res["program"] = True
        res["reason"] = "program"
        return res
    if _EXCL_INTERN_RE.search(title):
        res["reason"] = "intern"
        return res
    hard, soft = _required_yoe(text, title)
    # An explicitly entry-level / new-grad TITLE outranks a years line in
    # the body (federal "Entry to Expert Level" ladders list the expert
    # rung's 8 years; review 2026-09-28): tag STRETCH, don't exclude.
    if hard >= _YOE_EXCLUDE_MIN and (
            _EARLY_RE.search(title) or re.search(r"\bentry\b", title, re.I)):
        res["tags"].append(f"STRETCH({hard}+ yrs, entry-level title)")
        res["keep"] = True
        return res
    if hard >= _YOE_EXCLUDE_MIN:
        res["reason"] = f"yoe>={_YOE_EXCLUDE_MIN} ({hard}+ required)"
        return res
    if hard >= _YOE_STRETCH_MIN:
        res["tags"].append(f"STRETCH({hard}+ yrs)")
    elif soft >= _YOE_EXCLUDE_MIN:
        res["tags"].append(f"STRETCH({soft}+ yrs preferred)")
    res["keep"] = True
    return res


# ---- 3. Liveness: seen in the latest successful fetch of its board ---------
# 10-day window -> latest-fetch rule (audit: Clera "Junior AI Engineer" was
# gone after 09-22 and still surfaced 5 more nights). A posting is live when
# its last_seen_at is within _LIVE_SLACK_H of its board's newest last_seen
# (= that board's latest successful fetch) AND that fetch is within
# _LIVE_BOARD_MAX_H of now - so one failed fetch falls back to the previous
# night's fetch, two failed nights drop the board. ats_jobs boards are
# grouped per org; feed sources (remoteok / usajobs / hn_hiring) per source.
_LIVE_BOARD_MAX_H = int(os.environ.get("JOB_SWARM_LIVE_BOARD_MAX_H", "36"))
_LIVE_SLACK_H = int(os.environ.get("JOB_SWARM_LIVE_SLACK_H", "6"))
_LIVE_SQL = """
WITH lat AS (
  SELECT source,
         CASE WHEN source = 'ats_jobs' THEN org_key ELSE '' END AS grp,
         MAX(COALESCE(last_seen_at, added_at)) AS latest
  FROM docs
  WHERE source IN ({qm})
    AND COALESCE(last_seen_at, added_at) >= datetime('now', '-{board_max} hours')
  GROUP BY 1, 2)
SELECT d.doc_id
FROM docs d JOIN lat
  ON lat.source = d.source
 AND lat.grp = CASE WHEN d.source = 'ats_jobs' THEN d.org_key ELSE '' END
WHERE d.source IN ({qm})
  AND COALESCE(d.last_seen_at, d.added_at) >= datetime(lat.latest, '-{slack} hours')
"""


def _live_doc_ids(conn, sources: tuple) -> set:
    q = _LIVE_SQL.format(qm=",".join("?" for _ in sources),
                         board_max=_LIVE_BOARD_MAX_H, slack=_LIVE_SLACK_H)
    return {r[0] for r in conn.execute(q, (*sources, *sources))}


def _live_postings(conn, sources: tuple) -> tuple:
    """Pool = embedded postings seen in their board's latest fetch.
    -> (postings, n_stale_dropped)."""
    days = max(2, int(_LIVE_BOARD_MAX_H / 24) + 1)
    pool = swarm_db.recent_docs_by_source(conn, sources, days=days)
    live = _live_doc_ids(conn, sources)
    kept = [p for p in pool if p.get("doc_id") in live]
    return kept, len(pool) - len(kept)


# ---- 4. Ghost hygiene: per-org ghost score from docs history ---------------
# One query per night over all ats_jobs docs: per org, the share of postings
# that stayed open > 60 days (provider publish date -> last seen), how many
# closed (not seen within a day of the board's latest fetch) and after how
# long, and the repost-mill share. GHOST-RISK = >= _GHOST_MIN_N postings and
# long-open share > _GHOST_LONG_SHARE, UNLESS the org demonstrably turns
# roles over (>= 30% of its observed postings have closed: a board that
# closes reqs is hiring, not farming résumés) - OR a repost-mill share >=
# 25%. Live data 2026-09-28: the literal long-share rule alone flags 92/158
# orgs incl. OpenAI / Anthropic / CoreWeave; the churn guard is what keeps
# the tag meaningful. (Median time-to-close is computed and shown, but not
# gated on: the July history start and the 40-per-board cap evictions both
# inflate it for big boards.)
_GHOST_MIN_N = int(os.environ.get("JOB_SWARM_GHOST_MIN_N", "8"))
_GHOST_LONG_DAYS = int(os.environ.get("JOB_SWARM_GHOST_LONG_DAYS", "60"))
_GHOST_LONG_SHARE = float(os.environ.get("JOB_SWARM_GHOST_LONG_SHARE", "0.5"))
_GHOST_RISK_MULT = float(os.environ.get("JOB_SWARM_GHOST_RISK_MULT", "1.0"))
_GHOST_CHURN_SHARE = float(os.environ.get("JOB_SWARM_GHOST_CHURN_SHARE", "0.30"))
_GHOST_MILL_SHARE = float(os.environ.get("JOB_SWARM_GHOST_MILL_SHARE", "0.25"))
_LONG_OPEN_EXCLUDE_DAYS = float(os.environ.get("JOB_SWARM_LONG_OPEN_DAYS", "90"))
# Closures are only real from the day last_seen started refreshing for every
# posting on a polled board (2026-09-28 deploy); before that a "closure" was
# mostly a 40-per-board cap eviction. Count closures from then on, and keep
# the tag silent until the window is long enough to judge churn.
_GHOST_SINCE = os.environ.get("JOB_SWARM_GHOST_SINCE", "2026-09-28")
_GHOST_MIN_WINDOW_DAYS = int(os.environ.get("JOB_SWARM_GHOST_MIN_WINDOW_DAYS", "21"))
_GHOST_ORG_SQL = """
WITH g AS (
  SELECT org_key, MAX(COALESCE(last_seen_at, added_at)) AS latest
  FROM docs WHERE source = 'ats_jobs' GROUP BY org_key)
SELECT d.org_key AS org_key,
  COUNT(*) AS n,
  SUM(CASE WHEN julianday(COALESCE(d.last_seen_at, d.added_at))
              - julianday(COALESCE(d.date, d.added_at)) > {long_days}
           THEN 1 ELSE 0 END) AS n_long,
  SUM(CASE WHEN COALESCE(d.last_seen_at, d.added_at) < datetime(g.latest, '-1 day')
                AND COALESCE(d.last_seen_at, d.added_at) >= '{since}'
           THEN 1 ELSE 0 END) AS n_closed,
  GROUP_CONCAT(CASE WHEN COALESCE(d.last_seen_at, d.added_at) < datetime(g.latest, '-1 day')
                AND COALESCE(d.last_seen_at, d.added_at) >= '{since}'
           THEN round(julianday(COALESCE(d.last_seen_at, d.added_at))
                      - julianday(COALESCE(d.date, d.added_at)), 1) END) AS closed_days,
  SUM(CASE WHEN json_valid(d.extra) AND json_extract(d.extra, '$.repost_mill')
           THEN 1 ELSE 0 END) AS n_mill
FROM docs d JOIN g ON g.org_key = d.org_key
WHERE d.source = 'ats_jobs'
GROUP BY d.org_key
"""


def _ghost_window_mature(now: datetime = None) -> bool:
    now = now or datetime.now()
    try:
        since = datetime.strptime(_GHOST_SINCE, "%Y-%m-%d")
    except ValueError:
        return True
    return (now - since).days >= _GHOST_MIN_WINDOW_DAYS


def _ghost_stats_from_rows(rows, now: datetime = None) -> dict:
    """rows: dict-likes with org_key, n, n_long, n_closed, closed_days,
    n_mill -> {org_key: stats}. Split out of the SQL for unit tests.
    risk stays False until the closure window is mature."""
    mature = _ghost_window_mature(now)
    out = {}
    for r in rows:
        n = int(r["n"] or 0)
        if not n:
            continue
        closed = []
        for x in str(r["closed_days"] or "").split(","):
            try:
                closed.append(max(0.0, float(x)))
            except ValueError:
                pass
        closed.sort()
        med = (closed[len(closed) // 2] if len(closed) % 2 else
               (closed[len(closed) // 2 - 1] + closed[len(closed) // 2]) / 2
               ) if closed else None
        long_share = int(r["n_long"] or 0) / n
        closed_share = int(r["n_closed"] or 0) / n
        mill_share = int(r["n_mill"] or 0) / n
        churn_ok = closed_share >= _GHOST_CHURN_SHARE
        risk = mature and n >= _GHOST_MIN_N and (
            (long_share > _GHOST_LONG_SHARE and not churn_ok)
            or mill_share >= _GHOST_MILL_SHARE)
        out[r["org_key"]] = {
            "n": n, "long_share": round(long_share, 3),
            "closed_share": round(closed_share, 3),
            "median_closed_days": med, "mill_share": round(mill_share, 3),
            "risk": bool(risk)}
    return out


def _org_ghost_stats(conn) -> dict:
    try:
        rows = conn.execute(_GHOST_ORG_SQL.format(long_days=_GHOST_LONG_DAYS,
                                                  since=_GHOST_SINCE))
        return _ghost_stats_from_rows(rows)
    except Exception as e:      # noqa: BLE001 - ghost score is advisory
        print(f"WARN [Ghost] org ghost stats skipped: {e}")
        return {}


def _publish_age_days(p: dict, now: datetime = None):
    """Days since the PROVIDER's publish date (docs.date), or None when the
    board gave none (added_at is our crawl clock, not the employer's)."""
    d = (p.get("date") or "").strip()
    if not d:
        return None
    try:
        dt = datetime.fromisoformat(d.replace("Z", "+00:00")[:19])
    except ValueError:
        try:
            dt = datetime.strptime(d[:10], "%Y-%m-%d")
        except ValueError:
            return None
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    return max(0.0, (now - dt.replace(tzinfo=None)).total_seconds() / 86400.0)


# ---- the pool gate used by compile_review AND application_forge -------------
def _gate_pool(postings: list, texts: dict, ghost: dict = None,
               boards: dict = None, now: datetime = None) -> tuple:
    """Apply _posting_gate + ghost hygiene to the (already liveness-
    filtered) pool. Mutates kept postings' extra (tags, lane, ghost_risk).
    -> (kept, programs, long_open, stats{reason: count})."""
    boards = boards if boards is not None else _load_target_boards()
    ghost = ghost or {}
    kept, programs, long_open, stats = [], [], [], {}
    for p in postings:
        text = texts.get(p.get("doc_id"), "") or ""
        g = _posting_gate(p, text, boards)
        ex = p.setdefault("extra", {})
        if g["lane"]:
            ex["lane"] = g["lane"]
        if g["program"]:
            programs.append(p)
            stats["program (weekly digest)"] = stats.get("program (weekly digest)", 0) + 1
            continue
        if not g["keep"]:
            key = g["reason"].split(" (")[0]
            stats[key] = stats.get(key, 0) + 1
            continue
        if g["tags"]:
            ex["stretch"] = g["tags"][0]
        # USAJOBS carries its own close date: past it, the announcement is
        # closed even if the feed still served it (review 2026-09-28).
        cd = str(ex.get("close_date") or "")[:10]
        if cd and cd < (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d"):
            stats["closed (close_date passed)"] = \
                stats.get("closed (close_date passed)", 0) + 1
            continue
        age = _publish_age_days(p, now)
        if age is not None and age > _LONG_OPEN_EXCLUDE_DAYS:
            p["publish_age"] = round(age, 1)
            long_open.append(p)
            stats[f"open>{int(_LONG_OPEN_EXCLUDE_DAYS)}d"] = \
                stats.get(f"open>{int(_LONG_OPEN_EXCLUDE_DAYS)}d", 0) + 1
            continue
        gs = ghost.get(p.get("org_key"))
        if gs and gs.get("risk"):
            ex["ghost_risk"] = gs
        kept.append(p)
    stats["kept"] = len(kept)
    return kept, programs, long_open, stats


def _funnel_line(label: str, n_in: int, stats: dict, n_stale: int = 0) -> str:
    parts = [f"{k} {v}" for k, v in sorted(stats.items(), key=lambda kv: -kv[1])
             if k != "kept"]
    return (f"[Gate] {label}: {n_in + n_stale} in pool, {n_stale} not in latest "
            f"board fetch, {stats.get('kept', 0)} kept; dropped: "
            + (", ".join(parts) or "none"))


_SKIP_TAG_RE = re.compile(r"(?<![\w-])(?:GHOST|EVERGREEN)(?![\w-])")


# ---- 5b. PROGRAMS_WEEKLY.md -------------------------------------------------
def _programs_weekly_due(path: str, now: datetime = None) -> bool:
    now = now or datetime.now()
    if now.weekday() == 0:
        return True
    try:
        return (now.timestamp() - os.path.getmtime(path)) > 7 * 86400
    except OSError:
        return True


def _write_programs_weekly(reports_dir: str, live_programs: list,
                           long_open: list, boards: dict,
                           name_by_org: dict = None, now: datetime = None,
                           force: bool = False) -> str:
    """Weekly curated digest: live program postings the swarm saw this week
    (US, not senior/bench) + the curated programs[] from target_boards.json
    + a short list of long-open (> 45d) top-lane roles that are still live.
    Written on Mondays or when the file is > 7 days old. -> path or ''."""
    path = os.path.join(reports_dir, "PROGRAMS_WEEKLY.md")
    now = now or datetime.now()
    if not force and not _programs_weekly_due(path, now):
        return ""
    name_by_org = name_by_org or {}
    lines = [f"# Programs digest - week of {now.strftime('%Y-%m-%d')}", "",
             "Fellowships, residencies and short-term contracts never take a "
             "daily slot (Liam, 2026-09-28). They are collected here once a "
             "week: first the live postings the swarm saw on company boards "
             "(US / US-remote, not senior, not bench), then the curated "
             "program list. Check each program's cohort dates before "
             "spending an evening on it.", ""]
    seen_urls = set()
    lines += ["## Live program postings (seen in the latest board fetch)", ""]
    if live_programs:
        for p in sorted(live_programs,
                        key=lambda q: (q.get("org_key") or "", q.get("title") or "")):
            ex = p.get("extra") or {}
            seen_urls.add(p.get("url"))
            org = name_by_org.get(p.get("org_key")) or p.get("org_key")
            lines.append(f"- **{org}** - [{(p.get('title') or '').strip()}]"
                         f"({p.get('url')}) - {ex.get('location') or '-'}"
                         f" · posted {p.get('date') or '?'}")
    else:
        lines.append("_None live on the polled boards this week._")
    lines += ["", "## Curated programs (target_boards.json)", ""]
    progs = boards.get("programs") or []
    if progs:
        for pr in progs:
            if pr.get("url") in seen_urls:
                continue
            lines.append(f"- **{pr.get('org', '?')}** - [{pr.get('name', '?')}]"
                         f"({pr.get('url', '')}) · {pr.get('cadence', '?')}"
                         + (f" - {pr['notes']}" if pr.get("notes") else ""))
    else:
        lines.append("_target_boards.json not deployed yet - no curated list._")
    if long_open:
        top = [p for p in long_open
               if _PRIORITY_LANE_RE.search(p.get("title") or "")
               or (p.get("extra") or {}).get("lane") in _TOP_LANES]
        top.sort(key=lambda p: p.get("publish_age") or 0)
        if top:
            lines += ["", "## Long-open but still live (top lanes, > "
                      f"{int(_LONG_OPEN_EXCLUDE_DAYS)} days since posting)", "",
                      "Kept out of the daily lane as ghost-job risk. Worth a "
                      "look only if you can confirm the team is still "
                      "hiring (a recent LinkedIn post, a referral, a "
                      "re-dated posting).", ""]
            for p in top[:15]:
                org = name_by_org.get(p.get("org_key")) or p.get("org_key")
                lines.append(f"- **{org}** - [{(p.get('title') or '').strip()}]"
                             f"({p.get('url')}) · {int(p.get('publish_age') or 0)}d")
    os.makedirs(reports_dir, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ---- 6. Re-rank inputs: persona + requirements excerpt + coherent score ----
_REQ_HEAD_RE = re.compile(
    r"\b(minimum qualifications|basic qualifications|required qualifications|"
    r"qualifications|requirements|what you'?ll need|what we'?re looking for|"
    r"what you bring|you have|you might be a fit|about you|who you are|"
    r"must[- ]haves?|you should have|you may be a good fit)\b\s*:?", re.I)


def _requirements_excerpt(text: str, title: str = "", n: int = 600) -> str:
    """~n chars of the posting's requirements section (the eligibility
    lines: years, degree, internship/fellowship, location) instead of the
    first 220 chars of company boilerplate the re-rank used to see."""
    t = html.unescape(html.unescape(text or ""))
    t = " ".join(re.sub(r"<[^>]+>", " ", t).split())
    if not t:
        return ""
    m = None
    for cand in _REQ_HEAD_RE.finditer(t):
        # skip a heading-word hit inside the first ~5% (usually the blurb)
        if cand.start() >= min(200, len(t) // 20):
            m = cand
            break
    if m is None:
        y = _YOE_RE.search(t) or re.search(
            r"\b(bachelor|master|ph\.?\s?d|degree)\b", t, re.I)
        start = max(0, y.start() - 150) if y else 0
    else:
        start = m.start()
    seg = t[start:start + n]
    return (seg[: n - 1] + "…") if len(t) - start > n else seg


_RESUME_TEX_CANDIDATES = (
    lambda: os.environ.get("JOB_SWARM_RESUME_TEX"),
    lambda: os.path.join(getattr(profile_engine, "PROFILE_DIR", ""), "resume.tex"),
    lambda: os.path.join(os.path.dirname(getattr(profile_engine, "PROFILE_DIR", "")
                                         or "."), "resume", "generated",
                         "master", "resume.tex"),
)


def _tex_plain(s: str) -> str:
    s = re.sub(r"\\(?:textbf|textit|emph|bfseries|itshape)\s*", "", s)
    s = re.sub(r"\\([%&$#_])", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = s.replace("{", " ").replace("}", " ").replace("~", " ")
    s = s.replace("--", "-")
    return " ".join(s.split())


def _persona_from_tex(path: str) -> str:
    with open(path) as f:
        tex = f.read()
    m = re.search(r"\\section\{Summary\}(.*?)\\section", tex, re.S)
    if not m:
        return ""
    summary = _tex_plain(m.group(1))
    skills = re.findall(r"\\skills\{([^}]*)\}\{([^}]*)\}", tex)
    projects = re.findall(r"\\entry\{([^}]*)\}", tex)
    parts = [summary]
    if skills:
        parts.append("Skills - " + "; ".join(
            f"{_tex_plain(a)}: {_tex_plain(b)}" for a, b in skills))
    if projects:
        parts.append("Projects/experience - " + "; ".join(
            _tex_plain(x) for x in projects[:6]))
    return " ".join(parts)[:1600]


def _candidate_persona(profile: dict = None) -> str:
    """Persona for the posting re-rank: the current resume.tex Summary /
    Skills / entries when a copy is reachable, else CANDIDATE_PERSONA; the
    lane rules are always appended."""
    base = ""
    for get in _RESUME_TEX_CANDIDATES:
        try:
            path = get()
        except Exception:       # noqa: BLE001
            path = None
        if path and os.path.exists(path):
            try:
                base = _persona_from_tex(path)
            except OSError:
                base = ""
            if base:
                base = "From the current resume: " + base
                break
    if not base:
        base = CANDIDATE_PERSONA
    return f"{base}\n{_PERSONA_LANES}"


_RERANK_WEIGHT = float(os.environ.get("JOB_SWARM_RERANK_WEIGHT", "0.15"))


def _blend_rerank(reranked: list, weight: float = None) -> None:
    """Fold the LLM's listwise order into the score instead of letting it
    override it (audit: re-rank order ran AGAINST the score on 7/8 nights
    and the displayed Score column no longer explained the order). Position
    i of n earns a factor 1 + w*(1 - 2i/(n-1)) (x1.15 for the model's #1,
    x0.85 for its last), so the model can break near-ties but can't lift a
    0.64 fellowship over a 1.07 FDE. The pre-rerank score is kept in
    score_pre_rerank; the caller re-sorts by the blended score, so the
    displayed Score is monotone in the displayed order."""
    w = _RERANK_WEIGHT if weight is None else weight
    n = len(reranked)
    for i, p in enumerate(reranked):
        p["score_pre_rerank"] = p["score"]
        p["rerank_pos"] = i + 1
        bonus = (1.0 - 2.0 * i / (n - 1)) if n > 1 else 0.0
        p["score"] = p["score"] * (1.0 + w * bonus)


# 2026-09-30 reranker bake-off (loop/harness rr_fusion.py): the x(1 +/- 0.15)
# multiplicative blend returned only ~12% of the LLM's gain, because head scores
# span ~30x (1.33 .. 0.04 in a typical top 24), so +/-15% almost never crosses
# two items. Gate-kept lists (12 lists x 24, hand grades, Qwen3.8-27B): input
# NDCG@12 0.813 -> blend 0.826 -> rank fusion a=0.7 0.893 -> pure LLM order
# 0.916. Fusion keeps the deterministic order as an anchor (the fellowship-over-
# FDE failure the blend guarded against is now removed upstream by the gate:
# programs go to the weekly digest, non-US/senior are hard-filtered).
_RERANK_MODE = os.environ.get("JOB_SWARM_RERANK_MODE", "fuse")      # fuse | blend
_RERANK_FUSE_A = float(os.environ.get("JOB_SWARM_RERANK_FUSE_A", "0.7"))


def _fuse_rerank(head: list, reranked: list, a: float = None) -> list:
    """Rank fusion of the deterministic head order and the LLM order:
    key = a*llm_pos + (1-a)*input_pos (ties -> LLM). The head's own score
    values are then re-dealt in fused order, so the displayed Score stays
    monotone in the displayed order and nothing crosses the head/tail
    boundary (the head's minimum score is unchanged). Returns the fused head."""
    a = _RERANK_FUSE_A if a is None else a
    ip = {id(p): i for i, p in enumerate(head)}
    lp = {id(p): i for i, p in enumerate(reranked)}
    fused = sorted(head, key=lambda p: (a * lp[id(p)] + (1 - a) * ip[id(p)], lp[id(p)]))
    dealt = sorted((p["score"] for p in head), reverse=True)
    for i, (p, sc) in enumerate(zip(fused, dealt)):
        p["score_pre_rerank"] = p["score"]
        p["rerank_pos"] = lp[id(p)] + 1
        p["fused_pos"] = i + 1
        p["score"] = sc
    return fused


def _extract_json(text: str, opener: str = "{", closer: str = "}"):
    """Parse-ladder for LLM output: strict JSON, then Python-dict style
    (models sometimes mimic single quotes), then light repairs."""
    start, end = text.find(opener), text.rfind(closer)
    if start == -1 or end == -1:
        return None
    frag = text[start: end + 1]
    try:
        return json.loads(frag)
    except Exception:
        pass
    try:
        obj = ast.literal_eval(frag)
        if isinstance(obj, (dict, list)):
            return obj
    except Exception:
        pass
    repaired = (frag.replace("“", '"').replace("”", '"')
                    .replace("‘", "'").replace("’", "'"))
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    try:
        return json.loads(repaired)
    except Exception:
        return None


# =====================================================================
# NODE 1 - PROFILE LOADER
# =====================================================================

async def profile_loader(state: JobSwarmState):
    print("[Node] profile_loader")
    # Deep-research people paste ingest: bind named humans from last night's
    # Gemini paste to their orgs (opens outreach gates before the memo node
    # runs). Best-effort - a bad/absent paste never blocks the pipeline.
    try:
        import research_engine
        research_engine.ingest_research()
    except Exception as e:
        print(f"[Research] people ingest skipped (non-fatal): {e}")
    result = await profile_engine.build_candidate_profile(query_vllm, PROFILE_CACHE)
    profile = result["profile"]
    tag = "rebuilt from changed documents" if result["rebuilt"] else "loaded from cache"
    if result["rebuilt"]:
        # Profile changed -> every unsent draft cites the OLD profile and can
        # no longer be trusted (2026-07-05 audit M5: the synthetic-persona
        # drafts must die the day the real resume lands, mechanically, not by
        # the human remembering). Supersede the drafts and put their orgs
        # back into rotation so the next run re-drafts against the new
        # profile. Sent/replied/rejected orgs are untouched.
        conn = swarm_db.connect()
        n_memo = conn.execute(
            "UPDATE memos SET status = 'superseded' WHERE status = 'draft'"
        ).rowcount
        n_org = conn.execute(
            "UPDATE orgs SET status = 'audited' WHERE status = 'memo_drafted'"
        ).rowcount
        conn.commit()
        conn.close()
        if n_memo or n_org:
            print(f"[Profile] rebuilt -> {n_memo} stale draft(s) superseded, "
                  f"{n_org} org(s) returned to rotation")
    summary = (
        f"Candidate profile {tag}.\n"
        f"Headline: {profile.get('headline')}\n"
        f"Expertise matrix: {', '.join(profile.get('expertise_matrix') or [])[:600]}"
    )
    return {
        "messages": [{"role": "system", "name": "ProfileLoader", "content": summary}],
        "profile_path": result["profile_path"],
        "run_stats": {"profile_rebuilt": result["rebuilt"]},
    }


# =====================================================================
# NODE 2 - TRAJECTORY FILTER (embeddings + δ-shift GMM + Euler-Maruyama)
# =====================================================================

DECISIONS_PATH = os.path.expanduser("~/job_swarm/state/decisions.jsonl")


def _absorb_decisions(conn) -> None:
    """Apply dashboard inbox decisions (synced from the repo by the
    publisher). 'never' -> org permanently rejected; 'skip'/'applied' on a
    posting -> its URL never resurfaces in openings/forge. Append-only and
    idempotent - the whole file re-applies every night."""
    if not os.path.exists(DECISIONS_PATH):
        return
    # Funnel instrumentation (2026-07-06, pre-registered in the data repo's
    # jobs/PREREGISTRATION.md): every decision line is also an event in
    # funnel_events, keyed uniquely so the append-only file re-applies
    # idempotently. This is the table the weekly review and the 30/60/90-day
    # decision points read - it is the only evidence this system will have.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS funnel_events ("
        " ts TEXT NOT NULL, item_id TEXT, action TEXT NOT NULL,"
        " kind TEXT, lane TEXT, org_key TEXT, url TEXT,"
        " freshness_days REAL, artifact_depth TEXT,"
        " UNIQUE(ts, item_id, action))")
    never, urls, found_contacts, liked = set(), set(), {}, {}
    n_events = 0
    with open(DECISIONS_PATH, errors="replace") as f:
        for ln in f:
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                continue
            act = d.get("action")
            if act and d.get("ts"):
                # item_id falls back to org_key then '' - SQLite treats NULLs
                # as DISTINCT in UNIQUE constraints, so warm 'sent' lines
                # (which carry no card id) re-inserted on EVERY nightly
                # re-apply and the funnel tally compounded (+2/night from
                # 2026-08-25 until caught 2026-08-28).
                n_events += conn.execute(
                    "INSERT OR IGNORE INTO funnel_events (ts, item_id, action,"
                    " kind, lane, org_key, url, freshness_days, artifact_depth)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (d["ts"], d.get("id") or d.get("org_key") or "", act,
                     d.get("kind"), d.get("lane"),
                     d.get("org_key"), d.get("url"), d.get("freshness_days"),
                     d.get("artifact_depth"))).rowcount
            if act == "never" and d.get("org_key"):
                never.add(d["org_key"])
            elif act in ("skip", "applied") and d.get("url"):
                urls.add(d["url"])
            elif act == "contact" and d.get("org_key") and d.get("value"):
                # Human found an address (find-contact chore / check-in):
                # {"action":"contact","org_key":"x","value":"a@b.com"}.
                # Stored in meta and merged into the org's contacts at memo
                # selection, re-opening the deliverable-contact gate.
                found_contacts[d["org_key"]] = {"email": str(d["value"]).strip()}
            elif act == "liked":
                # Taste signal: "this role is my style (and here is why)".
                # Keyed by url (falling back to card id) so a re-like just
                # refreshes the note; the whole file re-applies nightly, so
                # meta ends up reflecting the latest like per item.
                key = d.get("url") or d.get("id")
                if key:
                    liked[key] = {"ts": d["ts"], "url": d.get("url"),
                                  "org_key": d.get("org_key"),
                                  "note": (d.get("note") or "").strip()}
            elif (act == "sent" and d.get("lane") == "warm"
                    and d.get("org_key")):
                # A warm-lane send IS first contact (2026-08-25 audit: it was
                # only logged to funnel_events, so the org never entered the
                # 'contacted' status machine and followups_due never fired -
                # tamarindbio sat shortlisted with a silent thread). Forward-
                # only: never downgrade, never clobber an earlier timestamp.
                conn.execute(
                    "UPDATE orgs SET status = 'contacted', contacted_at = "
                    "COALESCE(contacted_at, ?) WHERE org_key = ? "
                    "AND status NOT IN ('rejected')",
                    (d["ts"], d["org_key"]))
    if found_contacts:
        manual = json.loads(swarm_db.get_meta(conn, "manual_contacts", "{}"))
        merged = {**manual, **{k: {**manual.get(k, {}), **v}
                               for k, v in found_contacts.items()}}
        if merged != manual:
            swarm_db.set_meta(conn, "manual_contacts", json.dumps(merged))
            print(f"[Decisions] {len(found_contacts)} manual contact(s) stored")
    n_rej = 0
    for k in never:
        n_rej += conn.execute(
            "UPDATE orgs SET status = 'rejected' WHERE org_key = ? "
            "AND status != 'rejected'", (k,)).rowcount
    old = set(json.loads(swarm_db.get_meta(conn, "suppressed_urls", "[]")))
    if urls - old:
        swarm_db.set_meta(conn, "suppressed_urls",
                          json.dumps(sorted(old | urls)))
    if liked != json.loads(swarm_db.get_meta(conn, "liked_items", "{}")):
        swarm_db.set_meta(conn, "liked_items", json.dumps(liked))
    conn.commit()
    if never or urls or n_events or liked:
        print(f"[Decisions] {n_rej} org(s) newly rejected, "
              f"{len(urls)} posting URL(s) suppressed, "
              f"{len(liked)} liked item(s) on record, "
              f"{n_events} new funnel event(s) logged")


_EXEC_ACTIONS = ("sent", "applied", "followed_up", "done")
_OUTCOME_ACTIONS = ("replied", "screen", "interview", "offer")


def _funnel_lines() -> list:
    """Per-lane tally of executed actions and outcomes from funnel_events,
    rendered for the queue header. Deliberately a TALLY, not a verdict:
    the pre-registered sample sizes (jobs/PREREGISTRATION.md in the data
    repo) decide when comparison against base rates means anything."""
    conn = swarm_db.connect()
    try:
        rows = conn.execute(
            "SELECT COALESCE(lane, 'other') AS lane, action,"
            " COUNT(*) AS n,"
            " SUM(CASE WHEN ts >= datetime('now', '-7 days') THEN 1 ELSE 0"
            " END) AS n7"
            " FROM funnel_events GROUP BY lane, action").fetchall()
        first_ts = conn.execute(
            "SELECT MIN(ts) AS t FROM funnel_events WHERE action IN "
            "('sent','applied','followed_up','done')").fetchone()["t"]
    except Exception:
        return []
    finally:
        conn.close()
    lanes: dict = {}
    for r in rows:
        d = lanes.setdefault(r["lane"], {"exec": 0, "exec7": 0})
        if r["action"] in _EXEC_ACTIONS:
            d["exec"] += r["n"]
            d["exec7"] += r["n7"]
        elif r["action"] in _OUTCOME_ACTIONS:
            d[r["action"]] = d.get(r["action"], 0) + r["n"]
    lanes = {k: v for k, v in lanes.items() if v["exec"] or
             any(v.get(o) for o in _OUTCOME_ACTIONS)}
    if not lanes:
        return []
    out = [
        "## Funnel to date - your logged actions, the only evidence that counts",
        "",
        "| Lane | 7d | Total | Replies | Screens | Interviews | Offers |",
        "|---|---|---|---|---|---|---|",
    ]
    for lane in ("breadth", "warm", "deep", "ops", "other"):
        v = lanes.get(lane)
        if not v:
            continue
        out.append(
            f"| {lane} | {v['exec7']} | {v['exec']} "
            f"| {v.get('replied', 0)} | {v.get('screen', 0)} "
            f"| {v.get('interview', 0)} | {v.get('offer', 0)} |")
    out += [
        "",
        "*Tally, not verdict - the pre-registered thresholds and 30/60/90-day "
        "decision rules live in jobs/PREREGISTRATION.md. Log outcomes by "
        "tapping the executed card in the app (replied / screen booked / "
        "interview / offer) - that tap is what writes the event.*",
    ]
    # Pre-registration clock: day counts run from the FIRST executed action.
    if first_ts:
        try:
            day = (datetime.now() -
                   datetime.strptime(first_ts[:10], "%Y-%m-%d")).days
        except ValueError:
            day = None
        if day is not None:
            deep_done = lanes.get("deep", {}).get("exec", 0)
            nxt = ("day-30 execution check" if day < 30 else
                   "day-60 artifact kill switch" if day < 60 else
                   "day-90 lane reallocation" if day < 90 else
                   "past day 90 - reallocation rules apply every review")
            out += [
                f"*Pre-registration clock: day {day} since the first logged "
                f"send. Next checkpoint: {nxt}. Artifact kill-switch "
                f"progress: {deep_done}/15 deep-lane ships.*",
            ]
    out.append("")
    return out


def _posting_excerpt(text: str, title: str, n: int = 320) -> str:
    """Readable role blurb for a card: unescape (ATS text arrives
    double-escaped), strip tags, drop the leading title repetition."""
    t = html.unescape(html.unescape(text or ""))
    t = " ".join(re.sub(r"<[^>]+>", " ", t).split())
    lead = (title or "").split(" — ")[0].strip()
    if lead and t.lower().startswith(lead.lower()):
        t = t[len(lead):].lstrip(" .:-")
    return (t[: n - 1] + "…") if len(t) > n else t


def _facet_background(embs, facets):
    """Mean facet-similarity across a set of posting embeddings. A facet that
    is close to EVERY posting (the infra nouns - SLURM/Docker/HPC - that the
    2026-07-12 audit found winning every card) has a high background; one that
    is close only to a few has a low one. Subtracting this makes _facet_matches
    surface what is DISTINCTIVE about each posting instead of the candidate's
    highest-magnitude generic facets. Returns a per-facet vector, or None."""
    if facets is None or not embs:
        return None
    F = facets / (np.linalg.norm(facets, axis=1, keepdims=True) + 1e-9)
    V = np.asarray(embs, dtype=np.float32)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    return (F @ V.T).mean(axis=1)   # shape (n_facets,)


def _facet_matches(emb, facets, names, k: int = 2, bg=None) -> str:
    """Top-k profile facets a posting matches - the 'why you fit' card line
    (2026-07-06 review). With bg (see _facet_background) the ranking is by
    DISTINCTIVE similarity (sim - background), so a bio posting surfaces ESM-2
    rather than the SLURM/HPC facet that matched everything (2026-07-12 audit).
    Internal 'project: NN_...' filename facets are skipped - they aren't a
    readable why-you-match line. Labels are never truncated mid-word."""
    if emb is None or facets is None or not names:
        return ""
    v = np.asarray(emb, dtype=np.float32)
    v = v / (np.linalg.norm(v) or 1.0)
    F = facets / (np.linalg.norm(facets, axis=1, keepdims=True) + 1e-9)
    sim = F @ v
    if bg is not None and len(bg) == len(sim):
        sim = sim - bg
    picks = []
    for i in np.argsort(sim)[::-1]:
        if i >= len(names):
            continue
        label = str(names[i])
        if label.lower().startswith("project:"):
            continue
        picks.append(_wclip(label, 90))
        if len(picks) >= k:
            break
    return "; ".join(picks)


_CJK_RE = re.compile(
    "[　-ヿ㐀-䶿一-鿿豈-﫿＀-￯]")


def _cjk_heavy(title: str) -> bool:
    """True when a title is substantially CJK/fullwidth - a multinational's
    Japan/China listing the human can't even read; noise in his queue."""
    t = (title or "").strip()
    return bool(t) and len(_CJK_RE.findall(t)) > 0.2 * len(t)


def _posting_filter(conn):
    """-> callable(posting) that drops rejected orgs, suppressed URLs, and
    CJK-script titles."""
    rejected = {r["org_key"] for r in conn.execute(
        "SELECT org_key FROM orgs WHERE status = 'rejected'")}
    suppressed = set(json.loads(swarm_db.get_meta(conn, "suppressed_urls", "[]")))
    return lambda p: (p["org_key"] not in rejected
                      and p["url"] not in suppressed
                      and not _cjk_heavy(p.get("title")))


async def trajectory_filter(state: JobSwarmState):
    print("[Node] trajectory_filter")
    # Absorb the human's checkbox marks from TRACKER.md first, so orgs marked
    # sent/replied/dropped in vim are hands-off for tonight's targeting -
    # then the dashboard inbox decisions (never-this-company, skipped posts).
    import tracker_engine
    conn = swarm_db.connect()
    tracker_engine.sync_marks(conn)
    _absorb_decisions(conn)
    conn.close()

    ingest_path = state.get("ingest_payload_path") or latest_ingest_payload(RAW_DIR)
    loaded = profile_engine.load_profile(PROFILE_CACHE)

    shortlist_path = await asyncio.to_thread(
        trajectory_engine.run_filter_engine, ingest_path,
        {"embedding": loaded["embedding"], "facets": loaded.get("facets")},
        TELEMETRY_DIR
    )
    with open(shortlist_path) as f:
        telemetry = json.load(f)

    top = telemetry["shortlist"][:10]
    lines = [
        f"Filter engine: {telemetry['n_orgs_evaluated']} orgs evaluated, "
        f"{telemetry['n_new_docs']} new docs. Top 10 by prescore:"
    ]
    for o in top:
        lines.append(
            f"  {o['display_name'][:48]:48s} prescore={o['prescore']:.3f} "
            f"align={o['alignment']:.3f} regime={o['regime']} "
            f"hurdle={o['hurdle_prob']:.2f}"
        )
    return {
        "messages": [{"role": "system", "name": "TrajectoryFilter", "content": "\n".join(lines)}],
        "ingest_payload_path": ingest_path,
        "shortlist_path": shortlist_path,
        "run_stats": {**state.get("run_stats", {}),
                      "orgs_evaluated": telemetry["n_orgs_evaluated"],
                      "new_docs": telemetry["n_new_docs"]},
    }


# =====================================================================
# NODE 3 - LLM AUDIT (the elite computational auditor)
# =====================================================================

_AUDIT_SYSTEM_PROMPT = (
    "You are an elite computational auditor evaluating whether an organization is in a "
    "technical Hurdle State - facing statistical or computational bottlenecks it cannot "
    "resolve with its current expertise. You will receive the organization's recent public "
    "output (grant abstracts, papers, descriptions) plus a candidate expertise matrix.\n\n"
    "Evaluate three strict criteria: (1) extract the core technical bottleneck implied by "
    "the texts; (2) assess whether their models/pipelines are sensitive to high-dimensional "
    "distribution shift; (3) score how precisely the candidate's expertise matrix addresses "
    "the bottleneck.\n\n"
    "Output ONLY one strictly valid JSON object - double quotes on every key and "
    "string, no preamble, no markdown fences. Exact shape:\n"
    '{"organization_name": "...", "bottleneck_diagnosis": "...", '
    '"distribution_shift_risk": true, "alignment_score": 0.0, '
    '"intervention_vector": "..."}\n'
    "  organization_name: string\n"
    "  bottleneck_diagnosis: highly technical 2-3 sentence summary\n"
    "  distribution_shift_risk: boolean\n"
    "  alignment_score: float 0.0-1.0 - candidate skill applicability\n"
    "  intervention_vector: the ONE specific candidate skill that solves the bottleneck\n"
    "Be objective and calibrated: most organizations should score below 0.5. Ground every "
    "claim in the provided text only.\n"
    "EVIDENCE DISCIPLINE: you also receive the evidence volume (document count and "
    "sources). A single document - one abstract, one filing, one page - is NOT "
    "sufficient evidence of a real, addressable bottleneck, however well its topic "
    "matches the candidate. With one document, score alignment_score at most 0.5 and "
    "say in bottleneck_diagnosis that the diagnosis rests on thin evidence."
)


async def _audit_one(org: dict, expertise: str, run_date: str) -> dict:
    # NO quant signals in the prompt: the audit is the INDEPENDENT second
    # opinion on the quant filter; feeding it prescore/regime anchors it.
    # Evidence carries real text excerpts, not titles - the auditor cannot
    # diagnose a bottleneck from headlines.
    src_mix = ", ".join(sorted({e["source"] for e in org.get("evidence", [])})) or "unknown"
    user_prompt = (
        f"ORGANIZATION: {org['display_name']}\n"
        f"EVIDENCE VOLUME: {org.get('n_docs') or len(org.get('evidence', []))} "
        f"document(s) in corpus, sources: {src_mix}\n"
        f"RECENT PUBLIC OUTPUT (with document excerpts):\n"
        f"{_evidence_block(org)}\n\n"
        f"CANDIDATE EXPERTISE MATRIX:\n{expertise}"
    )
    response = await query_vllm(_AUDIT_SYSTEM_PROMPT, user_prompt,
                                max_tokens=600, schema=_AUDIT_SCHEMA)
    audit = _extract_json(response) or {
        "organization_name": org["display_name"],
        "bottleneck_diagnosis": f"AUDIT PARSE FAILURE: {response[:300]}",
        "distribution_shift_risk": False,
        "alignment_score": 0.0,
        "intervention_vector": None,
    }
    # Hard calibration fence (2026-07-05 audit M6): 1-doc orgs averaged HIGHER
    # LLM alignment (0.605, max 1.0) than 2-5-doc orgs (0.26-0.43) - a single
    # well-matched abstract reads as a perfect bottleneck story because
    # nothing contradicts it. The prompt asks for restraint; this clamp
    # guarantees it whatever the model does.
    try:
        a_s = float(audit.get("alignment_score") or 0.0)
    except (TypeError, ValueError):
        a_s = 0.0
    if int(org.get("n_docs") or 0) <= 1 and a_s > 0.6:
        a_s = 0.6
        audit["alignment_capped"] = "single-document org: audit score clamped to 0.6"
    audit["alignment_score"] = a_s
    audit["org_key"] = org["org_key"]
    audit["prescore"] = org["prescore"]
    return audit


async def llm_audit(state: JobSwarmState):
    print("[Node] llm_audit")
    with open(state["shortlist_path"]) as f:
        telemetry = json.load(f)
    shortlist = telemetry["shortlist"][:AUDIT_TOP_N]

    loaded = profile_engine.load_profile(PROFILE_CACHE)
    expertise = "\n".join(f"- {s}" for s in loaded["profile"].get("expertise_matrix") or [])
    run_date = datetime.now().strftime("%Y-%m-%d")

    audits = await asyncio.gather(*[_audit_one(o, expertise, run_date) for o in shortlist])

    conn = swarm_db.connect()
    for a in audits:
        swarm_db.store_audit(conn, a["org_key"], run_date, a)
        # 'memo_drafted' protected: an unsent draft must stay visible in the
        # tracker's Ready-to-send section, not silently revert to 'audited'.
        conn.execute(
            "UPDATE orgs SET status = 'audited' WHERE org_key = ? "
            "AND status NOT IN ('memo_drafted', 'contacted', 'followed_up', "
            "'replied', 'rejected')",
            (a["org_key"],),
        )
    conn.commit()
    conn.close()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    audit_path = os.path.join(TELEMETRY_DIR, f"audits_{timestamp}.json")
    with open(audit_path, "w") as f:
        json.dump({"run_date": run_date, "audits": audits}, f, indent=2)

    strong = sorted(
        (a for a in audits if a.get("alignment_score", 0) >= MEMO_MIN_ALIGNMENT),
        key=lambda a: a["alignment_score"], reverse=True,
    )
    lines = [f"LLM audit: {len(audits)} orgs audited; {len(strong)} above "
             f"{MEMO_MIN_ALIGNMENT} alignment threshold."]
    for a in strong[:8]:
        lines.append(f"  {a['organization_name'][:44]:44s} align={a['alignment_score']:.2f} "
                     f"-> {str(a.get('intervention_vector'))[:60]}")
    return {
        "messages": [{"role": "assistant", "name": "LLMAudit", "content": "\n".join(lines)}],
        "audit_path": audit_path,
        "run_stats": {**state.get("run_stats", {}), "audited": len(audits),
                      "above_threshold": len(strong)},
    }


# =====================================================================
# NODE 4 - STRATEGY SYNTHESIS (contact + dossier handoff, no drafting)
# =====================================================================

# The memo drafter, its verify pass and its cross-model critic were retired
# 2026-07-15 at the human's request: applications go through company portals,
# not email, so a generated memo body was three LLM calls per org spent on
# text that was rewritten by hand anyway. The warm lane still researches the
# org (llm_audit) and finds a real person to contact - it just stops writing
# the email. See _contact_card_one below.

_MMR_LAMBDA = float(os.environ.get("JOB_SWARM_MMR_LAMBDA", "0.15"))

# ---------------------------------------------------------------------------
# Memo slot gate (2026-07-05 audit M1-M3). A memo slot is only spent on an
# org the human can actually email TODAY toward a job that can actually pay:
#   - academic research output (arXiv/grants) is excluded outright: the
#     audit found 77% of slots went to student "groups", and the outside
#     evidence found zero documented PI-cold-email -> industry conversions;
#   - orgs known ONLY through their ATS/regulatory exhaust (postings,
#     trials, 10-Ks, WARN) have no memo recipient - they belong in the
#     apply channel and INTEL;
#   - remaining orgs need a deliverable contact (email or HN username).
#     High scorers without one become find-contact chores instead, and a
#     manually discovered contact re-enters via the decisions log
#     ('contact' action -> meta manual_contacts).
# ---------------------------------------------------------------------------
_ACADEMIC_SOURCES = {"arxiv", "nsf", "nih", "sbir", "usaspending", "patents"}
_APPLY_ONLY_SOURCES = {"ats_jobs", "ats_seed", "remoteok", "usajobs",
                       "clinicaltrials", "ct_event", "tenk", "warn", "lca",
                       "formd_backfill", "sos_ny", "sos_co"}
_EMAILISH_RE = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")


def _deliverable_contact(contacts: dict) -> bool:
    for k, v in (contacts or {}).items():
        if not v:
            continue
        if k == "hn_user":
            return True   # messageable through the Who-is-Hiring thread
        if _EMAILISH_RE.search(str(v)):
            return True
    return False


def _memo_gate(org: dict, sources: set):
    """None if the org may hold a memo slot, else the human-readable reason.
    Contact check FIRST (2026-08-25 audit): the apply-only source rule used
    to run before it, so an ATS-only org could never enter the warm lane
    even with a discovered or hand-entered contact — which made the warm
    lane and the actual top targets disjoint by construction (14 of 17
    above-threshold orgs died on the source rule in one night). A real
    person to write to beats a source-class heuristic."""
    if _deliverable_contact(org.get("contacts")):
        return None
    if sources and sources <= _ACADEMIC_SOURCES:
        return "academic research output - no industry role to offer"
    if sources and sources <= _APPLY_ONLY_SOURCES:
        return "known only through postings/filings - apply channel, not cold email"
    return "no deliverable contact published"


def _mmr_select(pool: list, k: int) -> list:
    """
    Portfolio selection over the memo slots. The nightly memos are a weekly
    outreach PORTFOLIO, not k independent bets: pointwise top-k routinely
    put every slot in one sector. Greedy maximal-marginal-relevance -
    base score minus λ·(max cosine to an already-selected org's semantic
    state) - keeps the picks diversified across sectors/regimes at ~zero
    cost. Orgs whose embedding is unavailable diversify for free (sim 0).
    """
    if k <= 0 or not pool:
        return []
    conn = swarm_db.connect()
    vecs = {}
    for a in pool:
        v = swarm_db.org_recent_embedding(conn, a["org_key"])
        if v is not None:
            n = float(np.linalg.norm(v))
            if n > 0:
                vecs[a["org_key"]] = v / n
    conn.close()

    def base(a):
        return 0.6 * a.get("alignment_score", 0) + 0.4 * a.get("prescore", 0)

    remaining = list(pool)
    selected = []
    while remaining and len(selected) < k:
        best, best_val = None, -np.inf
        for a in remaining:
            penalty = 0.0
            va = vecs.get(a["org_key"])
            if va is not None and selected:
                sims = [float(va @ vecs[s["org_key"]]) for s in selected
                        if s["org_key"] in vecs]
                penalty = max(sims) if sims else 0.0
            val = base(a) - _MMR_LAMBDA * penalty
            if val > best_val:
                best, best_val = a, val
        selected.append(best)
        remaining.remove(best)
    return selected


_PROOF_STOP = frozenset((
    "the a an and or of for to in on with using a via built develop developed "
    "design designed implement implemented method model models system data "
    "analysis research paper published preprint python package released "
    "improved delivered presented validated based new online dual control "
    "candidate outcomes leadership program bundle tracking).").split())


def _rank_proof_points(org: dict, proof_points: list, evidence_txt: str) -> list:
    """Order the candidate's proof points by DOMAIN match to this org, so the
    ESM-2/protein story goes to a drug-discovery firm and the quant/QEC story
    goes to a trading firm - not the fixed proof_points[0] the memo drafter
    always used, nor the keyword grab the app forge fell into (2026-07-12 audit
    #6: Genesis Molecular AI got the quantum-error-correction story while the
    protein-LM thesis was ignored). Deterministic lexical overlap between each
    proof point's own words and the org's public text - domain-agnostic, no
    embeddings. Ties keep the profile's own order (proof_points[0] first)."""
    if not proof_points:
        return []
    org_terms = {w for w in re.findall(r"[a-z0-9+#-]{3,}",
                 f"{org.get('display_name','')} {evidence_txt}".lower())
                 if w not in _PROOF_STOP}
    scored = []
    for i, pp in enumerate(proof_points):
        text = f"{pp.get('claim','')} {pp.get('evidence','')}".lower()
        terms = {w for w in re.findall(r"[a-z0-9+#-]{3,}", text)
                 if w not in _PROOF_STOP}
        overlap = len(terms & org_terms)
        scored.append((overlap, -i, pp))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [pp for _, _, pp in scored]


def _contact_card_one(org: dict, audit: dict, profile: dict) -> dict:
    """The warm-lane handoff: WHO to contact and WHY they are worth contacting.

    No LLM call and no generated email. The org research already lives in the
    audit (bottleneck_diagnosis / intervention_vector) and the contact channels
    in org["contacts"]; this just assembles them into the record the dossier,
    the tracker and the inbox card all read. The human writes the email.
    """
    evidence_txt = _evidence_block(org)
    ranked_proofs = _rank_proof_points(
        org, profile.get("proof_points") or [], evidence_txt)
    return {
        "org_key": org["org_key"],
        "organization": org["display_name"],
        "contacts": org.get("contacts", {}),
        "alignment_score": audit.get("alignment_score"),
        "chosen_by": audit.get("chosen_by", "score"),
        # Domain-ranked so the dossier can show which of your projects is the
        # closest match to THIS org - the angle you would lead with.
        "proof_points": ranked_proofs[:3],
    }


async def _discover_github_people(pool: list, shortlist: dict, run_date: str) -> dict:
    """Resolve GitHub logins + commit-email contacts for high-alignment orgs
    that lack a deliverable contact today. Merges a found email into the org's
    contacts (opening the memo gate) and persists the full people list to meta
    for the dossier. Returns {org_key: {login, people}}. Best-effort: any
    failure leaves the pipeline exactly as it was."""
    try:
        import github_engine
    except Exception as e:
        print(f"[GitHub] engine import failed (non-fatal): {e}")
        return {}
    conn = swarm_db.connect()
    src_map = {r["org_key"]: set(json.loads(r["sources"] or "[]"))
               for r in conn.execute("SELECT org_key, sources FROM orgs")}
    # Only orgs that could actually use a memo: above alignment, no deliverable
    # contact yet, and not known solely through academic or apply-only exhaust
    # (those have no cold-email recipient regardless of GitHub presence).
    targets = []
    for a in pool:
        k = a["org_key"]
        org = shortlist.get(k)
        if not org or a.get("alignment_score", 0) < MEMO_MIN_ALIGNMENT:
            continue
        if _deliverable_contact(org.get("contacts")):
            continue
        srcs = src_map.get(k, set())
        if srcs and (srcs <= _ACADEMIC_SOURCES or srcs <= _APPLY_ONLY_SOURCES):
            continue
        targets.append({"org_key": k, "display_name": org["display_name"],
                        "website": org.get("website")})
    if not targets:
        conn.close()
        return {}
    try:
        found = await github_engine.find_github_people(targets)
    except Exception as e:
        print(f"[GitHub] discovery skipped: {e}")
        conn.close()
        return {}
    # Persist discovered emails as manual_contacts (opens the gate now and on
    # future nights) and merge into the in-memory shortlist for this run.
    manual = json.loads(swarm_db.get_meta(conn, "manual_contacts", "{}"))
    for k, payload in found.items():
        email = next((p["email"] for p in payload["people"] if p.get("email")), None)
        if email:
            merged = dict(shortlist[k].get("contacts") or {})
            if not _deliverable_contact(merged):
                merged["email"] = email
                merged["contact_basis"] = (
                    "email from a recent public commit to the org's GitHub "
                    f"({payload['login']}) - verify against the linked commit")
                shortlist[k]["contacts"] = merged
                manual[k] = {"email": email,
                             "contact_basis": merged["contact_basis"]}
    # MERGE into the persisted inventories, never overwrite: a night when
    # discovery finds nothing (rate-limited, no targets) must not erase
    # every previously-found person/contact (2026-08-25 audit: a {} night
    # wiped the mem0 and ionq people lists).
    prev_manual = json.loads(swarm_db.get_meta(conn, "manual_contacts", "{}"))
    prev_people = json.loads(swarm_db.get_meta(conn, "github_people", "{}"))
    swarm_db.set_meta(conn, "manual_contacts",
                      json.dumps({**prev_manual, **manual}))
    swarm_db.set_meta(conn, "github_people",
                      json.dumps({**prev_people, **found}))
    conn.commit()
    conn.close()
    return found


async def strategy_synthesis(state: JobSwarmState):
    print("[Node] strategy_synthesis")
    with open(state["audit_path"]) as f:
        audit_payload = json.load(f)
    with open(state["shortlist_path"]) as f:
        shortlist = {o["org_key"]: o for o in json.load(f)["shortlist"]}
    loaded = profile_engine.load_profile(PROFILE_CACHE)

    run_date = audit_payload["run_date"]
    pool = sorted(
        (a for a in audit_payload["audits"] if a["org_key"] in shortlist),
        key=lambda a: 0.6 * a.get("alignment_score", 0) + 0.4 * a.get("prescore", 0),
        reverse=True,
    )

    # Slot gate: sources per org + manually discovered contacts (check-in
    # 'contact' decisions land in meta manual_contacts and re-open the gate).
    conn_g = swarm_db.connect()
    src_map = {r["org_key"]: set(json.loads(r["sources"] or "[]"))
               for r in conn_g.execute("SELECT org_key, sources FROM orgs")}
    manual_contacts = json.loads(
        swarm_db.get_meta(conn_g, "manual_contacts", "{}"))
    # Re-draft suppression (audit F1: the same org held a slot two nights
    # running): an unsent draft younger than 14 days already sits in the
    # tracker - drafting it again burns a slot and risks a double-send.
    recent_drafts = {r["org_key"] for r in conn_g.execute(
        "SELECT DISTINCT org_key FROM memos WHERE status = 'draft' "
        "AND run_date >= date('now', '-14 days') "
        "AND run_date < date('now')")}
    conn_g.close()
    for k, extra_contacts in manual_contacts.items():
        if k in shortlist and isinstance(extra_contacts, dict):
            merged = dict(shortlist[k].get("contacts") or {})
            merged.update({kk: vv for kk, vv in extra_contacts.items() if vv})
            shortlist[k]["contacts"] = merged

    # GitHub people channel: for high-alignment orgs that would otherwise be
    # gated on "no deliverable contact", resolve the org's GitHub login and
    # pull a named human + commit email. A discovered email opens the memo
    # gate exactly as a manually-found contact does; the full people list is
    # persisted for the dossier so the human can pick the right recipient.
    github_people = await _discover_github_people(pool, shortlist, run_date)

    gated, contact_chores = [], []
    for a in pool:
        if a["org_key"] in recent_drafts:
            continue    # fresh unsent draft exists - tracker already shows it
        reason = _memo_gate(shortlist[a["org_key"]], src_map.get(a["org_key"], set()))
        if reason is None:
            gated.append(a)
        elif (reason.startswith("no deliverable contact")
              and a.get("alignment_score", 0) >= MEMO_MIN_ALIGNMENT):
            org = shortlist[a["org_key"]]
            what = str(a.get("bottleneck_diagnosis") or "").split(". ")[0]
            contact_chores.append({
                "org_key": a["org_key"], "org": org["display_name"],
                "align": a.get("alignment_score"),
                "website": org.get("website"),
                "what": what[:220],
                "contacts": org.get("contacts") or {},
            })
    if len(gated) < len(pool):
        print(f"[Strategy] slot gate: {len(gated)}/{len(pool)} audited orgs "
              f"memo-eligible; {len(contact_chores)} need a contact found")
    pool = gated

    eligible = [a for a in pool if a.get("alignment_score", 0) >= MEMO_MIN_ALIGNMENT]
    explore_pool = [a for a in pool
                    if 0.30 <= a.get("alignment_score", 0) < MEMO_MIN_ALIGNMENT]

    # Removal channel: an org whose careers board just went dark is in a
    # hiring freeze, and an org that filed a WARN layoff notice (≤90d) is
    # shrinking - a memo to either is wasted for a month or two.
    conn_fz = swarm_db.connect()
    frozen = swarm_db.frozen_org_keys(conn_fz) | swarm_db.warn_org_keys(conn_fz)
    conn_fz.close()
    if frozen:
        n_skipped = sum(1 for a in eligible + explore_pool if a["org_key"] in frozen)
        if n_skipped:
            print(f"[Strategy] {n_skipped} memo candidates skipped - "
                  f"hiring freeze (dark board) or WARN layoff filing")
        eligible = [a for a in eligible if a["org_key"] not in frozen]
        explore_pool = [a for a in explore_pool if a["org_key"] not in frozen]

    # ε-greedy slots: deterministic per night (seeded by date) so re-runs of
    # the same evening pick the same orgs.
    picker = random.Random(run_date)
    explore = (picker.sample(explore_pool, min(EXPLORE_SLOTS, len(explore_pool)))
               if explore_pool and EXPLORE_SLOTS > 0 else [])
    exploit = _mmr_select(eligible, max(MEMO_TOP_M - len(explore), 0))
    for a in exploit:
        a["chosen_by"] = "score"
    for a in explore:
        a["chosen_by"] = "explore"
    finalists = exploit + [a for a in explore if a not in exploit]

    # No await: building a contact card is pure assembly now, not an LLM call.
    memos = [_contact_card_one(shortlist[a["org_key"]], a, loaded["profile"])
             for a in finalists]

    conn = swarm_db.connect()
    for m in memos:
        swarm_db.store_contact(conn, m["org_key"], run_date, m["contacts"])
        # Status value kept as 'memo_drafted' for continuity: it is the
        # status-machine's "researched, contact found, not yet contacted"
        # state and is read in 9 places across 4 files. Nothing is drafted
        # any more - only the name is historical.
        conn.execute(
            "UPDATE orgs SET status = 'memo_drafted' WHERE org_key = ? "
            f"AND status NOT IN {swarm_db.HANDS_OFF_STATUSES!r}",
            (m["org_key"],),
        )
    # Log selection-time features: with the tracker's reply/drop outcomes this
    # becomes the dataset that replaces the hand-set 0.55/0.30/0.15 weights.
    for a in finalists:
        org = shortlist[a["org_key"]]
        swarm_db.log_outreach(
            conn, a["org_key"], a.get("alignment_score"), org.get("prescore"),
            org.get("hurdle_prob"), org.get("recency"), org.get("regime"),
            a.get("chosen_by", "score"))
    conn.commit()
    conn.close()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    memo_path = os.path.join(TELEMETRY_DIR, f"memos_{timestamp}.json")
    with open(memo_path, "w") as f:
        json.dump({"run_date": run_date, "memos": memos,
                   "contact_chores": contact_chores[:3]}, f, indent=2)

    return {
        "messages": [{"role": "assistant", "name": "StrategySynthesis",
                      "content": f"Prepared {len(memos)} contact cards "
                                 f"({len(explore)} exploration picks; contact + "
                                 f"dossier, no draft - you write the email)."}],
        "memo_path": memo_path,
        "run_stats": {**state.get("run_stats", {}), "memos_drafted": len(memos),
                      "explore_memos": len(explore)},
    }


# =====================================================================
# NODE 5 - APPLICATION FORGE (direct openings -> tailored materials)
# =====================================================================

_APP_SYSTEM_PROMPT = (
    "You prepare application materials for ONE specific job posting, for a human who "
    "will edit and submit them personally. You receive the posting text and the "
    "candidate's structured profile. Ground every claim ONLY in the profile.\n\n"
    "Output ONLY one JSON object - no preamble, no explanation, no markdown fences, "
    "nothing before the opening brace or after the closing brace. Strict JSON: double "
    "quotes on every key and string, internal quotes escaped, no trailing commas. "
    "Exact shape:\n"
    '{\n'
    '  "note": "...",\n'
    '  "resume_bullets": [{"theme": "...", "bullet": "..."}],\n'
    '  "keywords_matched": ["..."],\n'
    '  "keywords_missing": ["..."],\n'
    '  "likely_interview_topics": ["..."]\n'
    '}\n\n'
    "Field content:\n"
    "  note: 90-130 words for a portal's free-text box (NOT an email - no "
    "greeting, no sign-off). Write it in FIRST PERSON as the candidate ('I "
    "built...', 'my thesis...') - NEVER 'the candidate' or any third-person "
    "framing. Do NOT open with 'The posting' or any 'X aligns/matches with my "
    "experience' template: open with a concrete fact (a system I built, a "
    "result I obtained) and tie it to the posting's need in that same "
    "sentence. Then two or three sentences of evidence (concrete systems "
    "built, methods used, real numbers from the proof points); close by "
    "naming the single most relevant GitHub repo - at most one URL in the "
    "whole note (the human strips it if the note goes out as an email). No "
    "greeting fluff, no restating the resume.\n"
    "  resume_bullets: 3-5 items; theme = which experience this rewrites; bullet = resume "
    "bullet in the posting's own vocabulary (its TERMS, never its sentences), "
    "action verb first, with a "
    "number - or a bracketed [ADD REAL NUMBER: ...] prompt if the profile lacks one. "
    "A bracket never licenses a NEW accomplishment: only rewrite experiences "
    "the profile actually contains. NEVER convert the posting's own "
    "responsibilities or qualifications into past-tense candidate "
    "experience: if a bullet's substance is not in the profile, the "
    "experience does not exist - put the keyword in keywords_missing "
    "instead.\n"
    "  keywords_matched: posting keywords the candidate genuinely has evidence for - "
    "ONLY items that literally appear in (or are direct synonyms of) the profile's "
    "expertise_matrix, domains, or proof points.\n"
    "  keywords_missing: posting keywords the candidate does NOT have - list them "
    "honestly so the human knows the gap; never suggest faking them.\n"
    "  likely_interview_topics: 4-6 specific technical topics or question types "
    "this posting's interviews will probably probe, inferred from the posting text "
    "(named methods, systems, 'you will' duties) - so preparation is targeted. "
    "Include the missing keywords' topics: those are the gaps an interviewer "
    "finds first.\n\n"
    + _STYLE_RULES
)


# Post-parse lint for forge output (2026-08-25 audit: notes drifted into
# third person, 7/8 opened with "The posting's emphasis on...", and banned
# words slipped through — nothing policed forge output after the memo lint
# was retired). One corrective re-prompt on violation; a note that still
# fails is flagged for the human rather than silently shipped.
_FORGE_THIRD_PERSON_RE = re.compile(r"\bthe candidate(?:'s)?\b", re.I)
_FORGE_OPENER_RE = re.compile(r"^\s*the posting\b", re.I)
_FORGE_BANNED_RE = re.compile(
    r"\b(leverage[sd]?|spearheaded|passionate|delve|seamless(?:ly)?|"
    r"cutting-edge|showcas\w+|utiliz\w+|robust|excited to|I am writing to|"
    r"aligns perfectly|proven track record|hit the ground running|"
    r"I am confident in my ability)\b", re.I)


def _forge_style_issues(app: dict, posting_text: str = "") -> list:
    note = app.get("note") or ""
    texts = [note] + [(b or {}).get("bullet", "")
                      for b in app.get("resume_bullets") or []]
    issues = []
    if _FORGE_THIRD_PERSON_RE.search(note):
        issues.append("the note must be FIRST PERSON ('I built...'), "
                      "never 'the candidate'")
    if _FORGE_OPENER_RE.search(note):
        issues.append("the note must not open with 'The posting' - open "
                      "with a concrete fact about my own work")
    hits = sorted({m.group(0).lower()
                   for t in texts for m in _FORGE_BANNED_RE.finditer(t)})
    if hits:
        issues.append("banned phrasing used: " + ", ".join(hits))
    # JD-echo: a bullet that reproduces a 6-word run of the posting verbatim
    # is the JD's responsibilities pasted into the candidate's biography
    # (2026-08-28/29 audits: a Tower HPC draft fabricated support duties, a
    # NETC draft claimed the JD's "formulating statistical methods..." as
    # past work). Bullets may reuse the posting's TERMS, never its sentences.
    if posting_text:
        jd = re.sub(r"\W+", " ", posting_text.lower())
        for t in texts[1:]:
            words = re.sub(r"\W+", " ", t.lower()).split()
            for i in range(len(words) - 5):
                run = " ".join(words[i:i + 6])
                if run in jd:
                    issues.append(
                        "a resume bullet copies the posting verbatim "
                        f"('{run}...') - bullets must restate MY experience "
                        "from the profile, never the posting's duties")
                    break
    return issues


async def _forge_one(posting: dict, profile: dict) -> dict:
    links = profile.get("links") or {}
    # Domain-rank the proof points against THIS posting so the cover letter
    # leads with the story that matches the company's field, not whichever one
    # keyword-collided first (2026-07-12 audit #6). Surfaced explicitly so they
    # survive the profile-JSON length clip below.
    ranked_proofs = _rank_proof_points(
        {"display_name": posting.get("title", "")},
        profile.get("proof_points") or [],
        f"{posting.get('title','')} {(posting.get('text') or '')[:2500]}")
    profile_trimmed = {k: v for k, v in profile.items()
                       if not k.startswith("_") and k != "proof_points"}
    user_prompt = (
        f"POSTING: {posting['title']}\n"
        f"POSTING TEXT:\n{(posting.get('text') or '')[:3500]}\n\n"
        f"CANDIDATE PROFILE:\n{json.dumps(profile_trimmed, indent=1)[:2600]}\n"
        f"CANDIDATE PROOF POINTS (ranked by domain match to THIS posting - lead "
        f"with the first unless a later one fits the company's field better; do "
        f"NOT pick by superficial keyword overlap):\n{json.dumps(ranked_proofs, indent=1)}\n"
        f"CANDIDATE GITHUB: {links.get('github') or '[ADD YOUR GITHUB URL TO profile/]'}"
    )
    response = await query_vllm(_APP_SYSTEM_PROMPT, user_prompt,
                                max_tokens=1400, schema=_APP_SCHEMA)
    app = _extract_json(response) or {"note": f"FORGE PARSE FAILURE: {response[:400]}",
                                      "resume_bullets": [], "keywords_matched": [],
                                      "keywords_missing": []}
    # Style lint: one corrective re-prompt, then flag whatever remains.
    posting_text = posting.get("text") or ""
    issues = _forge_style_issues(app, posting_text)
    if issues and not app["note"].startswith("FORGE PARSE FAILURE"):
        retry_prompt = (
            user_prompt + "\n\nYour previous draft violated hard rules: "
            + "; ".join(issues) + ".\nPrevious draft:\n"
            + json.dumps({k: app.get(k) for k in
                          ("note", "resume_bullets", "keywords_matched",
                           "keywords_missing", "likely_interview_topics")})
            + "\nRewrite the full JSON fixing these violations and changing "
              "nothing else.")
        fixed = _extract_json(await query_vllm(
            _APP_SYSTEM_PROMPT, retry_prompt,
            max_tokens=1400, schema=_APP_SCHEMA))
        if fixed:
            app = fixed
        issues = _forge_style_issues(app, posting_text)
        if issues:
            app["note"] = "[STYLE: " + "; ".join(issues) + "] " + (app.get("note") or "")
    # Grounding: a "keyword you can honestly claim" must actually trace to
    # the profile — anything that doesn't is moved to the honest-gap list
    # (2026-08-25 audit: a note claimed CI/CD and TypeScript from nowhere).
    prof_blob = json.dumps(profile).lower()

    def _grounded(kw: str) -> bool:
        words = [w for w in re.findall(r"[a-z0-9+#]+", kw.lower()) if len(w) > 2]
        if not words:
            return True
        return sum(w in prof_blob for w in words) >= (len(words) + 1) // 2

    moved = [k for k in app.get("keywords_matched") or [] if not _grounded(k)]
    if moved:
        app["keywords_matched"] = [k for k in app["keywords_matched"]
                                   if k not in moved]
        app["keywords_missing"] = list(app.get("keywords_missing") or []) + moved
    # Reverse direction (2026-08-29 audit: a CPSC draft listed "Python/SQL"
    # as an honest gap - Python is a core skill). A "missing" keyword whose
    # EVERY word appears in the profile is a false gap: promote it. Stricter
    # than _grounded (all words, not majority) so a half-match like
    # "distributed training" stays an honest gap; degree/tenure words are
    # exempt - "PhD" being mentioned in the profile doesn't mean he has one.
    def _fully_grounded(kw: str) -> bool:
        if re.search(r"ph\.?d|doctor|master|bachelor|degree|years?\b", kw,
                     re.I):
            return False
        words = [w for w in re.findall(r"[a-z0-9+#]+", kw.lower())
                 if len(w) > 2]
        return bool(words) and all(w in prof_blob for w in words)

    promoted = [k for k in app.get("keywords_missing") or []
                if _fully_grounded(k)]
    if promoted:
        app["keywords_missing"] = [k for k in app["keywords_missing"]
                                   if k not in promoted]
        app["keywords_matched"] = list(app.get("keywords_matched") or []) + promoted
    app["posting_title"] = posting["title"]
    app["url"] = posting["url"]
    app["align"] = posting.get("align")
    app["days_open"] = posting.get("days_open")
    app["salary"] = (posting.get("extra") or {}).get("salary")
    app["location"] = (posting.get("extra") or {}).get("location")
    return app


async def application_forge(state: JobSwarmState):
    """Tailored note + resume bullet rewrites for the top direct openings."""
    print("[Node] application_forge")
    import trajectory_engine
    loaded = profile_engine.load_profile(PROFILE_CACHE)
    profile_vec = loaded["embedding"]

    conn = swarm_db.connect()
    # Same liveness rule as the queue: seen in the board's latest fetch.
    postings, n_stale = _live_postings(
        conn, ("ats_jobs", "remoteok", "hn_hiring", "usajobs"))
    facets = loaded.get("facets")
    # never to rejected orgs or postings the human already dismissed
    keep = _posting_filter(conn)
    postings = [p for p in postings if keep(p)]
    # Hard-constraint gate BEFORE ranking so forge slots aren't spent tailoring
    # materials for roles the candidate is disqualified from (8+ YoE, PhD-only,
    # active clearance) - the same gate compile_review applies, else the queue
    # buries a role that APPLICATIONS.md still writes a cover letter for.
    ftext = {}
    if postings:
        fqm = ",".join("?" for _ in postings)
        ftext = {r["doc_id"]: r["text"] for r in conn.execute(
            f"SELECT doc_id, text FROM docs WHERE doc_id IN ({fqm})",
            [p.get("doc_id") for p in postings])}
    # 2026-09-28: the SAME hard gates as the queue (US-only, seniority /
    # intern / recruiter / sales / bench / >=5 yrs, lanes, programs, > 45d,
    # GHOST-RISK) - audit: 34 of 63 drafts went to reject-grade postings
    # (Gift City x5, Brazil x4, a recruiter role).
    _n_pool = len(postings)
    postings, _progs, _long, fstats = _gate_pool(
        postings, ftext, _org_ghost_stats(conn), _load_target_boards())
    print(_funnel_line("forge", _n_pool, fstats, n_stale))
    taste_mat = trajectory_engine.taste_vectors(conn)
    lane_mat, lane_open = _load_universe_lanes(conn)
    for p in postings:
        p["align"] = trajectory_engine.alignment_score(p["embedding"], profile_vec, facets)
    _stretch_align(postings)
    for p in postings:
        _dtext = ftext.get(p.get("doc_id"), "")
        if len((_dtext or "").strip()) < 200:
            # Title-only doc (unfetched Workday/Lever detail): every gate
            # below passes vacuously and align is title-cosine noise. Flag it
            # so the card says so and _score_posting demotes it mildly.
            p.setdefault("extra", {})["desc_unfetched"] = True
        hc_mult, hc_reasons = _hard_constraints(_dtext, p.get("title"))
        if hc_reasons:
            p.setdefault("extra", {})["hard_constraints"] = hc_reasons
        sub_mult, sub_reasons = _substance_penalty(_dtext, p.get("title"))
        if sub_reasons:
            p.setdefault("extra", {})["substance_gap"] = sub_reasons
        taste = trajectory_engine.taste_boost(p["embedding"], taste_mat)
        if taste > 1.0:
            p.setdefault("extra", {})["taste"] = round(taste, 3)
        lane_mult = _lane_openness_mult(p["embedding"], lane_mat, lane_open)
        if lane_mult != 1.0:
            p.setdefault("extra", {})["lane_openness"] = round(lane_mult, 3)
        p["score"] = (_score_posting(p) * _lca_demand_boost(conn, p["org_key"])
                      * hc_mult * sub_mult * taste * lane_mult
                      * _freshness_mult(p.get("days_open")))
    # fit × repost-forensics × seniority × LCA demand × substance-gap ×
    # freshness-decay; winnable (non-senior) roles get the forge slots first so
    # materials aren't spent on Staff/Manager screens
    postings.sort(key=lambda p: p["score"], reverse=True)
    # Same dedup as the review queue (2026-07-13 audit): don't spend forge slots
    # writing near-identical cover letters for one org's region-fanned posting.
    postings = _dedupe_postings(postings)
    # Winnable roles first: interns and senior/staff/TL titles are demoted so
    # materials go to the full-time, correctly-leveled openings before the rest.
    primary = [p for p in postings if not _SENIOR_RE.search(p["title"] or "")
               and not _INTERN_RE.search(p["title"] or "")]
    primary_ids = {id(p) for p in primary}
    rest = [p for p in postings if id(p) not in primary_ids]
    top = (primary + rest)[:APP_TOP_K]
    # Full text lives in the docs table, not in recent_docs_by_source - fetch it
    for p in top:
        row = conn.execute("SELECT text FROM docs WHERE doc_id = ?", (p["doc_id"],)).fetchone()
        p["text"] = row["text"] if row else ""
    conn.close()

    apps = await asyncio.gather(*[_forge_one(p, loaded["profile"]) for p in top])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    app_path = os.path.join(TELEMETRY_DIR, f"applications_{timestamp}.json")
    with open(app_path, "w") as f:
        json.dump({"applications": list(apps)}, f, indent=2)

    return {
        "messages": [{"role": "assistant", "name": "ApplicationForge",
                      "content": f"Forged materials for {len(apps)} direct openings."}],
        "application_path": app_path,
        "run_stats": {**state.get("run_stats", {}), "applications_forged": len(apps)},
    }


# =====================================================================
# NODE 5.5 - ARTIFACT NOMINATOR (proof-of-work briefs, with provenance)
# =====================================================================
#
# The honest version of an "automated consultant": the swarm never sends
# analysis anywhere - it nominates the ≤3 finalists where TWO DAYS of the
# candidate's own H100 time can produce a small, real artifact (reproduce a
# figure, benchmark a released tool, extend a result one step), and writes a
# brief with a full provenance chain: every claimed problem cites the source
# document (engine, date, URL) plus a verbatim quote that is programmatically
# checked against the actual excerpts. The human backtraces, builds the
# artifact, and opens the email with work already done - the one move no
# LinkedIn applicant can match.

# Nightly volume capped at 2 (2026-07-07 matching-report edit d): only 1-2
# artifacts can ship per week, so >2 full briefs a night is compute the human
# can never consume. Two highest-evidence nominations, full specs.
ARTIFACT_TOP_N = int(os.environ.get("JOB_SWARM_ARTIFACT_N", "2"))
_ARTIFACT_POOL = int(os.environ.get("JOB_SWARM_ARTIFACT_POOL", "16"))
# Cooldown before an org can be re-nominated. 14 days starved the deep lane
# (2026-07-12 audit: "gone quiet"): the handful of research-bearing orgs got
# nominated in one burst, then no buildable org resurfaced for two weeks while
# the human had already decided. 7 days returns them to rotation faster.
_ARTIFACT_COOLDOWN_DAYS = int(os.environ.get("JOB_SWARM_ARTIFACT_COOLDOWN", "7"))
# Evidence sources that actually expose a buildable, reproducible artifact (a
# paper, a released tool, a 10-K technical claim) vs. sources that are just a
# hiring signal (a job posting, a YC blurb). The 2026-07-12 audit found the
# pool sort ranking high-align pharma/big-co orgs whose ONLY evidence was job
# postings ABOVE arxiv/tool-bearing orgs, truncating the buildable ones out of
# the candidate list before the selection model ever saw them. This set floats
# them back up.
_BUILDABLE_SOURCES = {"arxiv", "github", "tenk", "nsf", "nih", "nsf_grants",
                      "nih_grants", "sbir", "patents", "clinicaltrials"}

_CLUSTER_RESOURCES = (
    "SLURM cluster: multiple 4×H100-80GB GPU nodes, large CPU/RAM batch "
    "nodes, apptainer containers with PyTorch/CUDA, Numba CUDA, vLLM serving "
    "Llama-3.3-70B, sentence-transformers, hmmlearn/scikit-learn."
)

# 2026-07-07, per Liam: the system must NOT write code for him ("it coding
# projects for me honestly is a waste of time") - he builds every artifact
# himself. What he wants from the overnight pass is a PROJECT SPEC: why this
# project was chosen (full provenance he can verify), and a well-written
# description of what to build. No fenced code blocks, ever.
_PROJECT_SPEC_PROMPT = (
    "You write a PROJECT SPEC for a proof-of-work artifact a human "
    "statistician will design and code entirely himself. Your job is the "
    "reasoning and the description - NEVER the code. Produce a markdown "
    "document with EXACTLY these sections:\n"
    "## Why this project (the provenance) - how the pipeline found it: "
    "which of THEIR documents shows the problem (cite engine, date, URL, "
    "with a short verbatim quote per claim), why it matters to this org "
    "right now, and why this candidate specifically can win it.\n"
    "## What to build - plain prose, 150-300 words: the artifact, the ONE "
    "technical claim it demonstrates, and what 'done' looks like. Describe "
    "approach and design considerations in words; do NOT write code or "
    "pseudo-code.\n"
    "## Success criteria - what must be true for this to impress: which "
    "metrics to measure (never invent their values - the human measures "
    "everything), what a recipient would check first, and the honest bar "
    "for 'send it' vs 'not good enough'.\n"
    "## Suggested resources - public repos, datasets, papers, and which "
    "cluster resources fit (by name only - no invocation commands).\n"
    "## How to present it - one short paragraph: how the finished artifact "
    "plugs into the outreach email and what the subject line should "
    "promise.\n\n"
    "HARD RULES: no fenced code blocks anywhere; never invent a benchmark "
    "result, dataset size, or speedup; no emojis; assume ZERO access to "
    "the org's internal systems, products, or paid APIs - the project must "
    "be buildable from public models, repos, and data alone."
)

_NOMINATE_SCHEMA = {
    "type": "object",
    "properties": {
        "nominations": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"org_index": {"type": "integer"},
                                     "reason": {"type": "string"}},
                      "required": ["org_index", "reason"]},
        },
    },
    "required": ["nominations"],
}

_BRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "problem_statement": {"type": "string"},
        "evidence_quotes": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"quote": {"type": "string"},
                                     "why_it_matters": {"type": "string"}},
                      "required": ["quote", "why_it_matters"]},
        },
        "artifact_plan": {
            "type": "object",
            "properties": {"goal": {"type": "string"},
                           "steps": {"type": "array", "items": {"type": "string"}},
                           "estimated_hours": {"type": "number"},
                           "cluster_usage": {"type": "string"}},
            "required": ["goal", "steps", "estimated_hours", "cluster_usage"],
        },
        "email_hook": {"type": "string"},
        "why_you": {"type": "string"},
    },
    "required": ["title", "problem_statement", "evidence_quotes",
                 "artifact_plan", "email_hook", "why_you"],
}

_NOMINATE_SYSTEM_PROMPT = (
    "You triage organizations for PROOF-OF-WORK opportunities. An opportunity "
    "exists when an org's public output exposes a legible, tractable technical "
    "problem a strong candidate could visibly advance in ≤2 days on an HPC "
    "cluster: a paper with reproducible claims, a released tool with an "
    "unmeasured performance ceiling, a benchmark or method that invites one "
    "concrete extension or stress test. REJECT orgs whose evidence is vague "
    "descriptions, marketing copy, or problems needing private data or "
    "months of work.\n\n"
    "You receive numbered organizations with document excerpts and the "
    "candidate expertise matrix. Nominate AT MOST {n} - fewer is fine; an "
    "empty list is a valid answer. Judge only from the provided excerpts.\n\n"
    "Output ONLY one strictly valid JSON object: "
    '{{"nominations": [{{"org_index": 0, "reason": "..."}}]}}'
)

_BRIEF_SYSTEM_PROMPT = (
    "You write a proof-of-work ARTIFACT BRIEF: a plan for a candidate to build "
    "one small, real technical artifact addressing a problem visible in an "
    "organization's public output, using his own HPC cluster time. The "
    "candidate builds it himself; you only plan. Hard rules:\n"
    "- Ground EVERY claim about the org in the provided excerpts. Each "
    "evidence_quotes.quote must be a VERBATIM substring copied from one "
    "excerpt (they are checked mechanically; paraphrases are discarded).\n"
    "- The artifact must be completable in ≤2 days (≤16 hours) with the "
    "stated cluster resources and PUBLIC data/code only. ZERO access to the "
    "org's internal systems, products, or paid APIs may be assumed - if "
    "their product is closed, plan the adjacent public-stack version "
    "(public models, public repos, published benchmarks) and measure THAT. "
    "A plan step the candidate cannot literally run on his own cluster "
    "tonight is a planning failure.\n"
    "- email_hook: 2-4 sentences the candidate could send AFTER building it. "
    "Since results don't exist yet, write result placeholders as "
    "'[AFTER BUILD: e.g. observed scaling knee at N GPUs]'. Describe the "
    "artifact in WORDS and close with a permission question ('want me to "
    "send the repo over?') - NEVER include a URL: links in a first cold "
    "email are a primary spam trigger. No employment vocabulary ('job', "
    "'hire', 'resume', 'position').\n"
    "- why_you: 1-2 sentences mapping the plan onto the candidate's actual "
    "expertise matrix - no invented skills.\n\n"
    + _STYLE_RULES + "\n\n"
    "Output ONLY one strictly valid JSON object, exact shape:\n"
    '{"title": "...", "problem_statement": "...", '
    '"evidence_quotes": [{"quote": "...", "why_it_matters": "..."}], '
    '"artifact_plan": {"goal": "...", "steps": ["..."], '
    '"estimated_hours": 0, "cluster_usage": "..."}, '
    '"email_hook": "...", "why_you": "..."}'
)


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def _verify_quotes(brief: dict, org: dict) -> None:
    """Provenance check: each quote must be a verbatim substring of one of
    the org's evidence excerpts/titles. Attaches the matched source doc
    (engine, date, url) so the human can backtrace, and flags misses -
    an unverifiable quote is treated as a hallucination, never evidence."""
    evidence = org.get("evidence", [])
    for eq in brief.get("evidence_quotes", []):
        q = _norm_ws(eq.get("quote", ""))
        eq["verified"] = False
        if len(q) < 15:
            continue
        for e in evidence:
            hay = _norm_ws(f"{e.get('title', '')} {e.get('excerpt', '')}")
            if q in hay:
                eq["verified"] = True
                eq["source"] = e.get("source")
                eq["source_title"] = e.get("title")
                eq["source_date"] = e.get("date")
                eq["source_url"] = e.get("url")
                break


def _brief_markdown(brief: dict, org: dict, audit: dict) -> str:
    """One brief -> markdown with the full provenance chain."""
    plan = brief.get("artifact_plan") or {}
    lines = [
        f"## {org['display_name']} - {brief.get('title', 'artifact opportunity')}",
        "",
        f"**The problem (as diagnosed from their public output):** "
        f"{brief.get('problem_statement', '')}",
        "",
        "### Provenance - how the swarm found this (backtrace before building)",
        "",
        f"- Pipeline: prescore={org.get('prescore')} · alignment="
        f"{org.get('alignment')} · regime={org.get('regime')} "
        f"(hurdle={org.get('hurdle_prob')}) · LLM-audit alignment="
        f"{audit.get('alignment_score')}",
        f"- Audited bottleneck: {audit.get('bottleneck_diagnosis', 'n/a')}",
        "",
        "Direct quotes from their documents (VERIFIED = verbatim match checked "
        "mechanically; treat UNVERIFIED as model error and check the source "
        "yourself before repeating the claim):",
        "",
    ]
    for eq in brief.get("evidence_quotes", []):
        if eq.get("verified"):
            lines.append(
                f"- VERIFIED: \"{eq.get('quote', '').strip()}\" - "
                f"[{eq.get('source')}] ({eq.get('source_date')}) "
                f"[{eq.get('source_title')}]({eq.get('source_url')})")
        else:
            lines.append(f"- UNVERIFIED: \"{eq.get('quote', '').strip()}\"")
        why = eq.get("why_it_matters")
        if why:
            lines.append(f"  - why it matters: {why}")
    lines += ["", "Full evidence trail (every document behind this org's scores):", ""]
    for e in org.get("evidence", []):
        lines.append(f"- [{e['source']}] ({e['date']}) [{e['title']}]({e['url']})")
    lines += [
        "",
        f"### The artifact (≤2 days of your cluster time)",
        "",
        f"**Goal:** {plan.get('goal', '')}",
        "",
        *[f"{i}. {s}" for i, s in enumerate(plan.get("steps", []), 1)],
        "",
        f"**Estimated effort:** ~{plan.get('estimated_hours', '?')} h · "
        f"**Cluster usage:** {plan.get('cluster_usage', '')}",
        "",
        "### The email it becomes (draft - send only AFTER the artifact exists)",
        "",
        "```",
        brief.get("email_hook", ""),
        "```",
        "",
        f"**Why you:** {brief.get('why_you', '')}",
        "",
        "---",
        "",
    ]
    return "\n".join(lines)


async def artifact_nominator(state: JobSwarmState):
    print("[Node] artifact_nominator")
    with open(state["shortlist_path"]) as f:
        shortlist = {o["org_key"]: o for o in json.load(f)["shortlist"]}
    audits = {}
    if state.get("audit_path"):
        with open(state["audit_path"]) as f:
            audit_payload = json.load(f)
            audits = {a["org_key"]: a for a in audit_payload["audits"]}
    loaded = profile_engine.load_profile(PROFILE_CACHE)
    expertise = "\n".join(f"- {s}" for s in
                          loaded["profile"].get("expertise_matrix") or [])
    run_date = datetime.now().strftime("%Y-%m-%d")

    # Candidate pool: audited orgs with substantive evidence, minus orgs
    # holding a fresh brief. Deliberately NOT filtered by hiring signals -
    # a company not hiring at all is exactly the "I saw your problem"
    # cold-channel this brief exists for. Academic-only orgs ARE excluded
    # (same rule as _memo_gate, same owner decision): the deep lane is the
    # most expensive channel and it targets industry, not grant-funded groups.
    def _academic(org):
        srcs = {e.get("source") for e in (org.get("evidence") or [])
                if e.get("source")}
        return bool(srcs) and srcs <= _ACADEMIC_SOURCES

    conn = swarm_db.connect()
    recent = swarm_db.recently_nominated_orgs(conn, days=_ARTIFACT_COOLDOWN_DAYS)
    conn.close()
    pool = [
        (a, shortlist[k]) for k, a in audits.items()
        if k in shortlist and k not in recent
        and not _academic(shortlist[k])
        and a.get("alignment_score", 0) >= 0.30
        and any((e.get("excerpt") or "").strip()
                for e in shortlist[k].get("evidence", []))
    ]

    def _buildable_evidence(org) -> int:
        """How many of this org's evidence docs come from a source that can
        expose a reproducible artifact (paper/tool/10-K), not just a hiring
        signal. The deep lane can only be grounded in these."""
        return sum(1 for e in (org.get("evidence") or [])
                   if e.get("source") in _BUILDABLE_SOURCES)

    # Ranking: alignment + prescore + a small evidence-volume bonus, PLUS a
    # buildable-source bonus (2026-07-12 audit) so an arxiv/tool-bearing org is
    # not truncated out of the candidate list by a higher-align org whose only
    # evidence is job postings - those can never yield a proof-of-work brief.
    pool.sort(key=lambda t: 0.6 * t[0].get("alignment_score", 0)
              + 0.4 * t[0].get("prescore", 0)
              + 0.08 * min(len(t[1].get("evidence") or []), 3)
              + 0.15 * min(_buildable_evidence(t[1]), 3),
              reverse=True)
    pool = pool[:_ARTIFACT_POOL]
    if not pool:
        print("[Artifact] no eligible orgs tonight")
        return {"messages": [{"role": "assistant", "name": "ArtifactNominator",
                              "content": "No artifact opportunities tonight."}],
                "artifact_path": None}
    n_buildable = sum(1 for _, o in pool if _buildable_evidence(o))
    print(f"[Artifact] pool of {len(pool)} ({n_buildable} with paper/tool/10-K "
          f"evidence); cooldown {_ARTIFACT_COOLDOWN_DAYS}d excluded {len(recent)} org(s)")

    # ---- Selection call: which orgs expose a buildable problem? ----------
    def _listing(subpool):
        return "\n\n".join(
            f"[{i}] {org['display_name']}\n"
            f"{_evidence_block(org, n=4, excerpt_chars=400)}"
            for i, (a, org) in enumerate(subpool))

    async def _select(subpool, prompt):
        sel_user = (f"CANDIDATE EXPERTISE MATRIX:\n{expertise}\n\n"
                    f"CLUSTER RESOURCES:\n{_CLUSTER_RESOURCES}\n\n"
                    f"ORGANIZATIONS:\n\n" + _listing(subpool))
        sel_raw = await query_vllm(prompt, sel_user, max_tokens=500,
                                   schema=_NOMINATE_SCHEMA)
        sel = _extract_json(sel_raw) or {}
        got = []
        for nom in (sel.get("nominations") or [])[:ARTIFACT_TOP_N]:
            try:
                idx = int(nom.get("org_index"))
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(subpool):
                got.append((subpool[idx][0], subpool[idx][1],
                            nom.get("reason", "")))
        return got, sel_raw

    picks, sel_raw = await _select(
        pool, _NOMINATE_SYSTEM_PROMPT.format(n=ARTIFACT_TOP_N))
    if not picks:
        # Silent-zero was the audit's "deep lane went quiet" - make the reason
        # visible (was it an empty pool, a parse failure, or a genuine no?), then
        # try ONCE more with an explicit nudge over the buildable-evidence orgs
        # so a real opportunity is not lost to first-pass over-caution.
        print(f"[Artifact] 0 nominations first pass; model said: "
              f"{(sel_raw or '')[:300]!r}")
        buildable_pool = [t for t in pool if _buildable_evidence(t[1])]
        if buildable_pool:
            nudge = _NOMINATE_SYSTEM_PROMPT.format(n=ARTIFACT_TOP_N) + (
                "\n\nThese organizations were pre-filtered to those with a paper, "
                "released tool, or technical filing in evidence. At least one "
                "very likely exposes a tractable extension or stress test - look "
                "hard before returning an empty list, but never invent a problem "
                "the excerpts do not support.")
            picks, sel_raw2 = await _select(buildable_pool, nudge)
            print(f"[Artifact] fallback pass over {len(buildable_pool)} "
                  f"buildable-evidence org(s): {len(picks)} nomination(s)")
            if not picks:
                print(f"[Artifact] fallback also empty; model said: "
                      f"{(sel_raw2 or '')[:300]!r}")

    # ---- Detail call per pick: the actual brief ---------------------------
    async def _one_brief(audit, org, reason):
        user = (
            f"ORGANIZATION: {org['display_name']}\n"
            f"WHY NOMINATED: {reason}\n"
            f"THEIR DOCUMENTS (quotes must be verbatim substrings of these "
            f"excerpts):\n{_evidence_block(org, n=6, excerpt_chars=900)}\n\n"
            f"AUDITED BOTTLENECK: {audit.get('bottleneck_diagnosis')}\n\n"
            f"CANDIDATE EXPERTISE MATRIX:\n{expertise}\n\n"
            f"CLUSTER RESOURCES:\n{_CLUSTER_RESOURCES}"
        )
        raw = await query_vllm(_BRIEF_SYSTEM_PROMPT, user,
                               max_tokens=1400, schema=_BRIEF_SCHEMA)
        brief = _extract_json(raw)
        if not brief:
            return None
        _verify_quotes(brief, org)
        brief["org_key"] = org["org_key"]
        brief["organization"] = org["display_name"]
        return brief

    briefs = [b for b in await asyncio.gather(
        *[_one_brief(a, o, r) for a, o, r in picks]) if b]

    # ---- Overnight project spec (2026-07-07, replaces the code scaffold):
    # the cluster does the finding and the reasoning while the human sleeps;
    # the human does ALL the code. The spec carries provenance (how the
    # project was found, with citations into their documents) and a prose
    # description of what to build. Top 2 briefs, one call each.
    async def _one_scaffold(b):
        org = shortlist.get(b["org_key"], {})
        plan = b.get("artifact_plan") or {}
        user = (
            f"ORGANIZATION: {b['organization']}\n"
            f"PROBLEM STATEMENT: {b.get('problem_statement')}\n"
            f"ARTIFACT GOAL: {plan.get('goal')}\n"
            f"PLAN STEPS: {json.dumps(plan.get('steps') or plan)}\n"
            f"THEIR DOCUMENTS:\n"
            f"{_evidence_block(org, n=4, excerpt_chars=600) if org else 'n/a'}\n\n"
            f"CANDIDATE EXPERTISE MATRIX:\n{expertise}\n\n"
            f"CLUSTER RESOURCES:\n{_CLUSTER_RESOURCES}"
        )
        md = await query_vllm(_PROJECT_SPEC_PROMPT, user, max_tokens=3500)
        if md and not md.startswith("Error connecting"):
            b["scaffold_md"] = (
                f"# Project spec: {b.get('title', 'artifact')} - "
                f"{b['organization']}\n\n"
                "> The reasoning and the target are below - the design and "
                "every line of code are yours. Verify the cited quotes "
                "against the linked sources before building.\n\n" + md)
        return b

    top_briefs = briefs[:2]
    if top_briefs:
        await asyncio.gather(*[_one_scaffold(b) for b in top_briefs])
        print(f"[Artifact] {sum(1 for b in top_briefs if b.get('scaffold_md'))} "
              f"overnight scaffold(s) generated")

    conn = swarm_db.connect()
    for b in briefs:
        swarm_db.store_artifact_brief(conn, b["org_key"], run_date,
                                      b.get("title"), b)
    conn.commit()
    conn.close()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    artifact_path = os.path.join(TELEMETRY_DIR, f"artifacts_{timestamp}.json")
    with open(artifact_path, "w") as f:
        json.dump({"run_date": run_date, "briefs": briefs}, f, indent=2)

    n_verified = sum(1 for b in briefs
                     for eq in b.get("evidence_quotes", []) if eq.get("verified"))
    return {
        "messages": [{"role": "assistant", "name": "ArtifactNominator",
                      "content": f"{len(briefs)} proof-of-work briefs drafted "
                                 f"({n_verified} quotes provenance-verified)."}],
        "artifact_path": artifact_path,
        "run_stats": {**state.get("run_stats", {}),
                      "artifact_briefs": len(briefs)},
    }


# =====================================================================
# Listwise sliding-window re-rank (2026-07-07 matching-report edit b).
# Cosine + the deterministic posting score rank what is SEMANTICALLY NEAR;
# they cannot read "this role wants exactly your regime-modeling + HPC combo"
# vs "adjacent but you'd lose the screen". A RankGPT-style listwise pass over
# the already-filtered top postings lets the nightly model reason about fit
# ACROSS postings (the signal a pointwise 0-1 score structurally can't see).
# Windowed from the bottom up so strong items bubble toward the top; runs on
# the nightly A100 model, ~20 extra calls, additive to (not replacing) the
# org audit. Best-effort: any failure leaves the deterministic order intact.
# =====================================================================
_RERANK_SCHEMA = {
    "type": "object",
    "properties": {
        "order": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["order"],
}

_RERANK_SYSTEM_PROMPT = (
    "You rank job postings by how likely ONE early-career candidate is to "
    "win an interview. Winning means he clears the recruiter screen "
    "(years, degree, location, level) AND the role needs what he has "
    "actually shipped - not mere topic overlap. You receive the candidate "
    "profile (current resume + lane priorities) and a numbered list of "
    "postings; each posting shows its title, an eligibility header "
    "(location, days open, tags) and its REQUIREMENTS section.\n"
    "Rules: (1) Prefer the TOP lanes named in the profile - forward-"
    "deployed, applied AI/ML, research engineer, ML infra / inference / GPU "
    "performance, LLM evals / agents - over everything else. (2) GPU/CUDA "
    "work and LLM serving are STRENGTHS, not gaps. (3) Rank DOWN postings "
    "whose requirements he fails: a required PhD, 3+ years in a specific "
    "domain he lacks, active clearance, heavy Kubernetes/Terraform or "
    "C++/Rust systems cores. (4) Explicit new-grad / early-career / "
    "'learning potential over years' language is a strong plus. "
    "(5) Never reward a posting for impressive company boilerplate.\n"
    "Return the posting NUMBERS ordered BEST-FIT FIRST.\n"
    # guided_json is best-effort (older vLLM 400s it and retries unguided), so
    # the prompt itself must demand the exact shape - the job-swarm db5375b
    # lesson: without this the unguided retry answers in prose and parses to
    # nothing.
    'Output ONLY JSON, no prose, exactly: {"order": [<numbers, best first, '
    "each posting number exactly once>]}"
)


async def _rank_window(items: list, expertise: str) -> list:
    """One window: returns a 0-based permutation (best-first) of len(items),
    or [] on failure (caller keeps the incoming order)."""
    # 2026-09-28: ~600 chars of the REQUIREMENTS section plus an
    # eligibility header, instead of the first 220 chars (company
    # boilerplate - "PhD, MD, JD required" and "As a Research Intern" were
    # invisible to the model).
    listing = "\n".join(
        f"{i + 1}. {(it.get('title') or '').strip()[:90]}"
        + (f" [{it['elig']}]" if it.get("elig") else "")
        + f" :: {(it.get('excerpt') or '').strip()[:620]}"
        for i, it in enumerate(items))
    user = (f"CANDIDATE PROFILE:\n{expertise}\n\n"
            f"POSTINGS (rank these {len(items)} best-fit first):\n{listing}")
    raw = await query_vllm(_RERANK_SYSTEM_PROMPT, user, max_tokens=200,
                           schema=_RERANK_SCHEMA)
    obj = _extract_json(raw) or {}
    order = obj.get("order") if isinstance(obj, dict) else None
    if not isinstance(order, list):
        return []
    seen, perm = set(), []
    for v in order:
        try:
            j = int(v) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= j < len(items) and j not in seen:
            seen.add(j)
            perm.append(j)
    for j in range(len(items)):          # append any the model dropped
        if j not in seen:
            perm.append(j)
    return perm


async def _rerank_postings(items: list, expertise: str,
                           window: int = 5, stride: int = 2,
                           iters: int = 2) -> list:
    """RankGPT sliding window: reorders `items` (best-first) in place across
    `iters` bottom-up passes. Returns the reordered list."""
    if len(items) <= 1 or not expertise:
        return items
    order = list(range(len(items)))
    for _ in range(iters):
        end = len(order)
        while end > 0:
            start = max(0, end - window)
            win = order[start:end]
            perm = await _rank_window([items[i] for i in win], expertise)
            if perm:
                order[start:end] = [win[j] for j in perm]
            if start == 0:
                break
            end -= stride
    return [items[i] for i in order]


# =====================================================================
# NODE 6 - COMPILE REVIEW QUEUE (terminal; output is for the HUMAN)
# =====================================================================

def _tech_lead_lines(leads) -> list:
    """Dossier fragment: who directs the relevant work, from public
    authorship. Names and papers only - find their published contact channel
    through the paper/org site yourself; the swarm doesn't harvest emails."""
    if not leads:
        return []
    lines = ["## Likely technical leads (from their recent publications)", ""]
    for ld in leads:
        works = "; ".join(
            f"[{w['title']}]({w['url']}) ({w['year']})" for w in ld["works"])
        lines.append(f"- **{ld['name']}** - senior/corresponding author on "
                     f"{ld['n_works']} recent papers: {works}")
    lines += ["", "> Address the memo to the person whose papers match the "
              "diagnosis - their published contact is on the paper itself.", ""]
    return lines


def _tenk_lines(row) -> list:
    """Dossier fragment: 10-K risk-factor language shift for public cos."""
    if not row:
        return []
    extra = json.loads(row["extra"] or "{}")
    delta = extra.get("ml_term_delta")
    if delta is None:
        return []
    direction = "+" if delta > 0 else ""
    return [
        f"**10-K signal:** ML/data vocabulary in Risk Factors moved "
        f"{direction}{delta} mentions YoY "
        f"([latest filing]({row['url']}), {row['date']}) - "
        + ("R&D language shifting toward your field."
           if delta > 0 else "no ML-ward drift in the latest filing."),
        "",
    ]


def _github_people_lines(gp) -> list:
    """Dossier fragment: named humans found on the org's public GitHub, with a
    deliverable commit email where one surfaced. The email that opened the memo
    gate is the first person carrying one; the rest are alternates the human
    can pick from. Every line links the commit/profile URL for backtracing."""
    if not gp or not gp.get("people"):
        return []
    lines = [f"## GitHub people ({gp['login']} - public org, verified by domain)",
             ""]
    for p in gp["people"]:
        who = f"**{p.get('name') or p.get('login')}**"
        if p.get("login") and p.get("name"):
            who += f" (@{p['login']})"
        bits = []
        if p.get("email"):
            bits.append(f"`{p['email']}`")
        if p.get("role_hint"):
            bits.append(p["role_hint"])
        tail = f" - {'; '.join(bits)}" if bits else ""
        src = f" [[commit/profile]({p['source_url']})]" if p.get("source_url") else ""
        lines.append(f"- {who}{tail}{src}")
    lines += ["", "> Commit emails are self-attested (the committer used them "
              "locally) - not SMTP-verified. Confirm the person still owns the "
              "role via the linked profile before sending.", ""]
    return lines


def _jobs_people_research_prompt(target_orgs: list, run_date: str) -> str:
    """Tomorrow's Gemini Deep Research homework for the JOBS desk (2026-07-07
    matching-report deliverable c). People-finding is the highest-value nightly
    ask: live web reconnaissance is Gemini's edge over the offline cluster.
    The human pastes this into Gemini, saves the output into jobs/research/,
    and the next nightly's research ingest binds the named people to orgs and
    opens the outreach gate. The structured trailer line is parsed mechanically
    - it MUST be emitted verbatim for each person or the ingest drops them."""
    orgs = [o for o in dict.fromkeys(target_orgs) if o][:12]
    org_block = "\n".join(f"- {o}" for o in orgs) or "- (no memo/apply targets tonight)"
    return f"""# Jobs Deep Research Prompt - {run_date}

Copy everything between the lines into Google Gemini Deep Research. Save the
full report into `jobs/research/` (the app's paste box on the jobs tab does
this for you). Tomorrow night's run ingests it and binds the people it finds to
these organizations, unlocking outreach the system currently gates off for lack
of a named contact.

---

Conduct an exhaustive public web reconnaissance on the following technology and
research organizations. My objective is to identify NAMED HUMANS in or near
their technical work - Engineering Leadership (CTO, VP/Head of Engineering,
Chief Scientist) and Senior/Staff/Lead Engineers and Research Scientists - so I
can write to a specific person about a specific technical problem.

Organizations:
{org_block}

Search these specific public sources: technical conference speaker schedules
(PyData, NeurIPS, ICML, KDD, USENIX, domain workshops) from 2024-2026;
engineering blog bylines on the org's own site; GitHub organization member and
top-contributor lists; recent podcast/webinar transcripts naming their staff as
guests; and press releases or talks quoting a named engineer. Do NOT search or
cite LinkedIn.

For each person you are confident about, END with one line in EXACTLY this
format (this is parsed automatically - do not vary the field names or the
pipes):
PERSON: <full name> | ROLE: <exact title> | ORG: <organization name, copied
from the list above> | EMAIL: <deliverable email if published publicly, else
none> | SOURCE: <URL where you verified the name-to-role-to-org link>

Rules: only people you can tie to the organization with a dated 2024-2026
public source; never guess an email (write none rather than infer); prefer the
person who would OWN a technical problem over a generalist recruiter. No emojis.

---
"""


def _research_people_lines(people) -> list:
    """Dossier fragment: named humans from the manual deep-research paste, each
    tied to a dated public source the human can verify."""
    if not people:
        return []
    lines = ["## People from deep research (verify each source before writing)", ""]
    for p in people[:8]:
        bits = [p.get("role")] if p.get("role") else []
        if p.get("email"):
            bits.append(f"`{p['email']}`")
        tail = f" - {'; '.join(bits)}" if bits else ""
        src = f" [[source]({p['source_url']})]" if p.get("source_url") else ""
        lines.append(f"- **{p.get('name')}**{tail}{src}")
    lines += ["", "> Found by Gemini from public web sources - confirm the "
              "name, role, and org against the linked source before sending.", ""]
    return lines


def _warm_path_lines(wp) -> list:
    """Dossier fragment: co-publication bridges from the home institution."""
    if not wp:
        return []
    lines = ["## Warm path - co-publications with your institution", ""]
    for b in wp["bridges"][:4]:
        home_side = ", ".join(b["home_authors"]) or "authors at your institution"
        lines.append(f"- ({b['year']}) *{b['title']}* - bridge: **{home_side}** "
                     f"co-published with {wp['institution']}. [{b['url']}]({b['url']})")
    lines += ["", "> A hallway intro through these names beats any cold memo - "
              "ask your professor first.", ""]
    return lines


def _ghost_role_lines(ghost, accel, hawkes=None) -> list:
    """Dossier fragment: predicted unposted role + hiring telemetry.
    Weak archetype matches are suppressed (audit K2: a cos=0.47 match once
    predicted a 'Director, Value Quantification' role for a student's
    single arXiv paper - misleading beats missing)."""
    lines = []
    if ghost and float(ghost.get("similarity") or 0) < 0.7:
        ghost = None
    if ghost:
        salary = (f"${ghost['market_median_salary']:,.0f} median at comparable orgs"
                  if ghost.get("market_median_salary") else "salary data pending")
        lines += [
            "## Ghost role (predicted, not yet posted)", "",
            f"Their semantic state sits nearest the **{ghost['archetype_titles'][0]}** "
            f"archetype (cos={ghost['similarity']}, {salary}, modeled on "
            f"{ghost['based_on_postings']} live postings). No matching role is posted - "
            "the memo proposes defining it.", "",
        ]
    if accel:
        lines += [
            f"**Hiring telemetry:** {accel['latest_total']} open roles on their board, "
            f"slope {accel['slope_per_day']:+.2f}/day over {accel['n_snapshots']} snapshots "
            f"({accel['latest_relevant']} currently relevant to you).", "",
        ]
    if hawkes:
        burst = hawkes["burst_ratio"]
        tag = ("ACTIVE BURST - hiring begets hiring; move now"
               if burst >= 2.0 else "near baseline")
        lines += [
            f"**Posting-arrival process (Hawkes):** intensity "
            f"{hawkes['intensity_now']}/day vs baseline {hawkes['baseline_per_day']}/day "
            f"(burst ratio ×{burst}, branching {hawkes['branching_ratio']}, "
            f"{hawkes['n_events']} arrivals/120d) - {tag}.", "",
        ]
    return lines


def _wclip(s, n: int) -> str:
    """Clip at a word boundary with an ellipsis - never mid-word."""
    s = (s or "").strip()
    if len(s) <= n:
        return s
    cut = s[:n].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or s[:n]) + "…"


def _loc_short(loc) -> str:
    """One readable location cell: first site +N, not nine cities."""
    if not loc:
        return "-"
    parts = [p.strip() for p in str(loc).split(";") if p.strip()]
    if len(parts) > 1:
        return f"{parts[0]} +{len(parts) - 1}"
    toks = [t.strip() for t in str(loc).split(",")]
    if len(toks) > 3:
        return f"{toks[0]} +{len(toks) - 1}"
    return ", ".join(toks[:2]) if len(toks) > 2 else str(loc)


def _fmt(x, nd: int = 2) -> str:
    """Human number: 0.557347 -> 0.56, 1.0 -> 1, None -> ?"""
    try:
        return f"{round(float(x), nd):g}"
    except (TypeError, ValueError):
        return "?" if x is None else str(x)


def _fmtlist(xs, nd: int = 3) -> str:
    if isinstance(xs, (list, tuple)) and xs:
        try:
            return "[" + ", ".join(f"{float(v):.{nd}f}" for v in xs) + "]"
        except (TypeError, ValueError):
            pass
    return str(xs)


# Target geography (Liam, 2026-09-28, BINDING): US + US-remote ONLY.
# The 2026-07-05 block-list with a lenient default (anything not on the
# block list counted as US-tier - Basel, Limerick, Gift City, Florianopolis,
# "Remoto" all leaked into the top-12) and the Europe/CA/AU allow-list are
# gone. Detection is POSITIVE (_us_location, RANK FIXES section): a US
# place, "United States"/USA/US, a US state or major US city, "Remote (US)",
# or - for a bare-remote/unknown location - strict US-only language in the
# body. Unknown is excluded. These wrappers keep the old call sites
# (discovery_engine.build_universe takes a geo_ok(loc) callable).


def _geo_ok(loc, text: str = "", title: str = "") -> bool:
    return _us_location(loc, title, text)[0]


def _geo_display_ok(loc, align=None) -> bool:
    """Location-only re-check for rendered rows. Rows that passed the pool
    gate on BODY evidence (bare 'Remote' + 'must be US-based') carry
    geo_ok=True and skip this; see compile_review."""
    return _geo_ok(loc)


def _abbr_money(x) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "?"
    if x >= 1e9:
        return f"${x / 1e9:.1f}B"
    if x >= 1e6:
        return f"${x / 1e6:.0f}M"
    return f"${x:,.0f}"


async def compile_review(state: JobSwarmState):
    print("[Node] compile_review")
    run_date = datetime.now().strftime("%Y-%m-%d")
    out_dir = os.path.join(REPORTS_DIR, run_date)
    os.makedirs(out_dir, exist_ok=True)
    # Same-day rerun: clear numbered dossiers from the earlier pass, or a
    # stale org keeps a dead 'NN_' file next to tonight's (two 01_*.md).
    for old in glob.glob(os.path.join(out_dir, "[0-9][0-9]_*.md")):
        os.remove(old)

    with open(state["shortlist_path"]) as f:
        shortlist = {o["org_key"]: o for o in json.load(f)["shortlist"]}
    audits = {}
    if state.get("audit_path"):
        with open(state["audit_path"]) as f:
            audits = {a["org_key"]: a for a in json.load(f)["audits"]}
    memos, contact_chores = [], []
    if state.get("memo_path"):
        with open(state["memo_path"]) as f:
            _memo_doc = json.load(f)
            memos = _memo_doc["memos"]
            contact_chores = _memo_doc.get("contact_chores", [])

    # GitHub people discovered during strategy_synthesis (persisted to meta so
    # the terminal node need not re-hit the API). Keyed by org_key.
    _conn_gp = swarm_db.connect()
    github_people = json.loads(swarm_db.get_meta(_conn_gp, "github_people", "{}"))
    research_people = json.loads(swarm_db.get_meta(_conn_gp, "research_people", "{}"))
    _conn_gp.close()

    # Warm paths: co-publication bridges from the home institution to the
    # finalists + top watchlist (research-heavy orgs resolve; startups won't).
    import warmpath_engine
    warm_targets = [m["organization"] for m in memos] + [
        o["display_name"] for o in list(shortlist.values())[:15]]
    try:
        warm_paths = await warmpath_engine.find_warm_paths(list(dict.fromkeys(warm_targets)))
    except Exception as e:
        print(f"[WarmPath] skipped: {e}")
        warm_paths = {}
    # Likely technical leads (published authorship only) for the memo targets
    try:
        tech_leads = await warmpath_engine.find_technical_leads(
            list(dict.fromkeys(m["organization"] for m in memos)))
    except Exception as e:
        print(f"[WarmPath] technical leads skipped: {e}")
        tech_leads = {}

    # Sector hiring calendars (2026 research, section 3): outreach timed to
    # budget cycles beats outreach timed to your own enthusiasm.
    _SEASON_NOTES = {
        1: "Pharma/CRO budgets just opened (calendar-year headcount) - biostat outreach peaks now.",
        2: "Pharma headcount live; bank model-risk backfills surge post-bonus (Feb-Mar).",
        3: "Bank model-risk backfill window (post-bonus attrition) still open.",
        4: "Between cycles - event-driven targets (funding, trials, expansions) carry the month.",
        5: "Between cycles - event-driven targets carry the month.",
        6: "Between cycles - event-driven targets carry the month.",
        7: "Quant 2027 campus cycle is ALREADY OPEN (IMC Graduate QR BS/MS, "
           "Optiver, SIG, D.E. Shaw; Jane Street/Citadel/HRT open Jul-Aug). "
           "Rolling review, seats largely committed by late October - "
           "submitting these outranks everything else this month.",
        8: "Quant/prop campus cycle OPEN (Aug-Oct) - next-summer reqs fill by year-end.",
        9: "Quant campus cycle open; second bank model-risk window (September).",
        10: "Federal FY just started - national labs/FFRDCs rush Q1 requisitions (Oct-Nov). Clearance-path applications land best NOW.",
        11: "Federal/lab Q1 requisition surge still open.",
        12: "Corporate freeze month - favor event-driven targets; prep January pharma outreach.",
    }
    index_lines = [
        f"# Job Swarm Review Queue - {run_date}",
        "",
        "The swarm researched, scored, and drafted overnight. You review, edit, "
        "and **send from your own email** - plain text, Tue-Thu 9-11am recipient "
        "time, no links in a first *outreach email* (portal free-text boxes are "
        "the exception - a GitHub link is fine there).",
        "",
        "**The morning order:** apply direct first, Day-1 postings first "
        "(recruiter review concentrates in the first 24-48h; late "
        "applications convert near zero) -> then the warm channel (follow-ups "
        "due, referral pass, outreach emails) -> then the deep block (the "
        "artifact build). Do as much or little as the day allows - but keep "
        "the order: the timing edge expires first.",
        "",
        f"**Season note:** {_SEASON_NOTES[datetime.now().month]}",
        "",
        "*Full raw feeds: [INTEL.md](INTEL.md).*",
        "",
    ]
    index_lines += _funnel_lines()
    intel_lines = [
        f"# Market Intel - {run_date}",
        "",
        "The raw feeds behind tonight's queue - everything the swarm drank, "
        "unabridged. Nothing here demands action; [REVIEW_QUEUE.md](REVIEW_QUEUE.md) "
        "already distilled it. Open this when you want the evidence behind a signal.",
        "",
    ]

    # ---- Follow-ups due: the highest-conversion 10 minutes of the day ------
    # Most replies come from the (single) follow-up. One per org, then let go.
    conn_fu = swarm_db.connect()
    due = swarm_db.followups_due(conn_fu, min_days=4)
    conn_fu.close()
    if due:
        index_lines += [
            "## Follow-ups due - contacted ≥4 days ago, no reply", "",
            "42% of all replies come from the follow-up (2026 benchmark data), "
            "and this system sends exactly ONE: short, with one new concrete "
            "detail - never 'just checking in' - then let go. After sending, "
            "mark **follow-up** in the outreach tracker or just say it in a "
            "check-in:", "",
        ]
        for o in due:
            sent = (o.get("contacted_at") or "")[:10]
            try:
                days = (datetime.now() - datetime.strptime(sent, "%Y-%m-%d")).days
                age = f"{days} days ago"
            except ValueError:
                age = "date unknown"
            index_lines.append(
                f"- **{o['display_name']}** (`{o['org_key']}`) - contacted {sent} ({age})"
            )
        index_lines += [""]

    # Memo section built separately so the queue can order channels by
    # expected yield (audit 2026-07-05): follow-ups, then direct openings
    # (the strongest channel), then memos.
    memo_q_lines = [
        f"## Tonight's contacts ({len(memos)}) - "
        "what they're stuck on, and your angle", "",
    ]

    # Latest 10-K doc per memo org (public companies only) for the dossier line
    conn_tk = swarm_db.connect()
    tenk_rows = {}
    for m in memos:
        row = conn_tk.execute(
            "SELECT url, date, extra FROM docs WHERE org_key = ? AND source = 'tenk' "
            "ORDER BY date DESC LIMIT 1", (m["org_key"],)).fetchone()
        if row:
            tenk_rows[m["org_key"]] = row
    conn_tk.close()

    for i, memo in enumerate(memos, 1):
        org = shortlist.get(memo["org_key"], {})
        audit = audits.get(memo["org_key"], {})
        slug = memo["org_key"][:40]
        dossier_name = f"{i:02d}_{slug}.md"

        contacts = memo.get("contacts", {})
        contact_lines = [
            f"- **{k}**: {', '.join(str(x) for x in v) if isinstance(v, list) else v}"
            for k, v in contacts.items() if v
        ] or ["- No published contact channel found - check the org website / paper PDFs."]
        evidence_lines = [
            f"- [{e['source']}] ({e['date']}) [{e['title']}]({e['url']})"
            for e in org.get("evidence", [])
        ]
        explore_note = (
            ["> **Exploration pick** - drawn from below the normal alignment "
             "threshold to gather calibration data. Send only if the dossier "
             "convinces you on its merits.", ""]
            if memo.get("chosen_by") == "explore" else [])
        dossier = "\n".join([
            f"# {memo['organization']}",
            "",
            *explore_note,
            f"**Alignment (LLM audit):** {_fmt(memo.get('alignment_score'))}   ",
            f"**Prescore (quant filter):** {_fmt(org.get('prescore'))}   ",
            f"**Evidence volume:** {org.get('n_docs')} doc(s) in corpus",
            "",
            "## Audited bottleneck",
            str(audit.get("bottleneck_diagnosis", "n/a")),
            "",
            f"**Intervention vector:** {audit.get('intervention_vector', 'n/a')}",
            "",
            "## Evidence trail",
            *evidence_lines,
            "",
            *_tenk_lines(tenk_rows.get(memo["org_key"])),
            "## Published contact channels",
            *contact_lines,
            "",
            *_github_people_lines(github_people.get(memo["org_key"])),
            *_research_people_lines(research_people.get(memo["org_key"])),
            *_tech_lead_lines(tech_leads.get(memo["organization"])),
            *_warm_path_lines(warm_paths.get(memo["organization"])),
            *_ghost_role_lines(org.get("predicted_role"), org.get("hiring_accel"),
                               org.get("hiring_hawkes")),
            "## Your closest work to theirs",
            "*(ranked by domain overlap with their public output - the top one "
            "is the story to lead with.)*",
            "",
            *(["- (no proof points in profile/)"] if not memo.get("proof_points")
              else [f"- **{pp.get('claim', '')}** - {pp.get('evidence', '')}"
                    for pp in memo.get("proof_points", [])]),
            "",
            "> No draft: you write the email. The bottleneck above is what to "
            "open on, the angle is what you bring, and these are the projects "
            "closest to their domain. After sending, mark **sent** for "
            f"`{memo['org_key']}` in the outreach tracker - or just say it in "
            f"a check-in (\"emailed {memo['organization']}\") and it's "
            "recorded for you.",
        ])
        with open(os.path.join(out_dir, dossier_name), "w") as f:
            f.write(dossier)
        explore_tag = (" · exploration pick" if memo.get("chosen_by") == "explore"
                       else "")
        memo_q_lines += [
            f"{i}. **{memo['organization'][:60]}** - align "
            f"{_fmt(memo.get('alignment_score'))} · prescore "
            f"{_fmt(org.get('prescore'))}{explore_tag} - "
            f"[contact + dossier]({dossier_name})",
            f"   - *Stuck on:* {' '.join(str(audit.get('bottleneck_diagnosis', 'n/a')).split())}",
            f"   - *Your angle:* {' '.join(str(audit.get('intervention_vector', 'n/a')).split())}",
            "",
        ]

    # Watchlist: strong quant signal, below memo threshold - tomorrow's candidates
    watch = [o for k, o in shortlist.items()
             if k not in {m["org_key"] for m in memos}][:20]
    intel_lines += ["", "## Watchlist (high prescore, no memo yet)", ""]
    for o in watch:
        intel_lines.append(f"- {o['display_name'][:60]} - prescore={_fmt(o['prescore'])}, "
                           f"regime={o['regime']}")

    # ---- Direct openings: live postings from company ATS boards, ranked ----
    # These are the fast channel - fresher than aggregators. Ranked by
    # fit × repost-forensics × seniority (_score_posting; the old staleness
    # boost was red-team REFUTED - age predicts ghost jobs, and Day-1
    # freshness is what converts, so the queue surfaces fresh first).
    # Staff/Manager screens an MS new grad won't clear are down-weighted.
    # Comp: disclosed salary, else the employer's H-1B LCA median when
    # lca_engine.py has been run.
    import trajectory_engine
    loaded_pf = profile_engine.load_profile(PROFILE_CACHE)
    profile_vec = loaded_pf["embedding"]
    pf_facets = loaded_pf.get("facets")
    conn = swarm_db.connect()
    # Liveness (2026-09-28): only postings seen in their board's latest
    # successful fetch (~36h), not anything seen in the last 10 days.
    postings, n_stale = _live_postings(conn, ("ats_jobs", "remoteok", "usajobs"))
    keep = _posting_filter(conn)
    postings = [p for p in postings if keep(p)]
    # Posting text for the gates (recent_docs_by_source omits text). One
    # batched read keyed by doc_id.
    ptext = {}
    if postings:
        pqm = ",".join("?" for _ in postings)
        ptext = {r["doc_id"]: r["text"] for r in conn.execute(
            f"SELECT doc_id, text FROM docs WHERE doc_id IN ({pqm})",
            [p.get("doc_id") for p in postings])}
    # Hard gates BEFORE scoring / top-30 / re-rank (RANK FIXES section):
    # US-only, seniority / intern / recruiter / sales / bench / >=5 yrs,
    # lane narrowing, programs -> weekly digest, > 45d -> out of the daily
    # lane, org GHOST-RISK tagged (x0.7 in _score_posting).
    tboards = _load_target_boards()
    ghost_stats = _org_ghost_stats(conn)
    _n_pool = len(postings)
    postings, live_programs, long_open, gate_stats = _gate_pool(
        postings, ptext, ghost_stats, tboards)
    gate_line = _funnel_line("direct openings", _n_pool, gate_stats, n_stale)
    print(gate_line)
    if not tboards["present"]:
        print(f"[Gate] {_target_boards_path()} absent - built-in lane fallbacks")
    taste_mat = trajectory_engine.taste_vectors(conn)
    lane_mat, lane_open = _load_universe_lanes(conn)
    for p in postings:
        p["align"] = trajectory_engine.alignment_score(p["embedding"], profile_vec, pf_facets)
    _stretch_align(postings)
    for p in postings:
        _dtext = ptext.get(p.get("doc_id"), "")
        if len((_dtext or "").strip()) < 200:
            # Title-only doc: gates pass vacuously, align is title-cosine
            # noise - flag for the card + mild demote in _score_posting.
            p.setdefault("extra", {})["desc_unfetched"] = True
        hc_mult, hc_reasons = _hard_constraints(_dtext, p.get("title"))
        if hc_reasons:
            p.setdefault("extra", {})["hard_constraints"] = hc_reasons
        sub_mult, sub_reasons = _substance_penalty(_dtext, p.get("title"))
        if sub_reasons:
            p.setdefault("extra", {})["substance_gap"] = sub_reasons
        taste = trajectory_engine.taste_boost(p["embedding"], taste_mat)
        if taste > 1.0:
            p.setdefault("extra", {})["taste"] = round(taste, 3)
        lane_mult = _lane_openness_mult(p["embedding"], lane_mat, lane_open)
        if lane_mult != 1.0:
            p.setdefault("extra", {})["lane_openness"] = round(lane_mult, 3)
        p["score"] = (_score_posting(p) * _lca_demand_boost(conn, p["org_key"])
                      * hc_mult * sub_mult * taste * lane_mult
                      * _freshness_mult(p.get("days_open")))
    postings.sort(key=lambda p: p["score"], reverse=True)

    # Listwise re-rank of the top slice (LLM reasons about fit across postings;
    # the deterministic score picks WHICH postings are in contention, the
    # re-rank refines their ORDER). Excerpts come from the constraint-gate read
    # above. Best-effort - the deterministic order stands if the model is down.
    _RERANK_N = int(os.environ.get("JOB_SWARM_RERANK_N", "24"))
    if len(postings) >= 4:
        head = postings[:_RERANK_N]
        for p in head:
            ex = p.get("extra") or {}
            p["excerpt"] = _requirements_excerpt(
                ptext.get(p.get("doc_id")) or "", p.get("title"))
            p["elig"] = " · ".join(x for x in (
                ex.get("location"), f"{int(p.get('days_open') or 0)}d open",
                ex.get("stretch"),
                "; ".join(ex.get("hard_constraints") or []) or None,
                "GHOST-RISK org" if ex.get("ghost_risk") else None) if x)
        try:
            persona_rr = _candidate_persona(loaded_pf.get("profile"))
            head_in = list(head)                 # deterministic order, pre-LLM
            reranked = await _rerank_postings(head, persona_rr)
            if _RERANK_MODE == "blend":
                # legacy: the LLM order moves a score by at most +/-_RERANK_WEIGHT
                _blend_rerank(reranked)
                postings.sort(key=lambda p: p["score"], reverse=True)
                print(f"[Rerank] listwise re-rank blended into top {len(head)} "
                      f"scores (weight ±{_RERANK_WEIGHT:.2f})")
            else:
                # rank fusion; scores re-dealt so Score stays monotone in order
                fused = _fuse_rerank(head_in, reranked)
                postings = fused + postings[len(head_in):]
                print(f"[Rerank] listwise re-rank fused into top {len(head)} "
                      f"(rank fusion a={_RERANK_FUSE_A:.2f})")
        except Exception as e:
            print(f"[Rerank] skipped (kept deterministic order): {e}")

    # Collapse cross-posted duplicates and cap per-org BEFORE slicing the slate
    # (2026-07-13 audit) so one org's region-fanned role can't fill the queue.
    _pre_dedupe = len(postings)
    postings = _dedupe_postings(postings)
    if _pre_dedupe != len(postings):
        print(f"[Dedup] direct-openings {_pre_dedupe} -> {len(postings)} postings")

    # Card enrichment (2026-07-06 review: "i have no idea what the company
    # is" / "shouldnt it explain the role?"): org display names, a plain-text
    # role excerpt, and the top profile facets each posting matches.
    # Labels aligned to pf_facets (expertise items + one per project file). Fall
    # back to expertise_matrix for caches built before _facet_labels existed.
    exp_names = (loaded_pf["profile"].get("_facet_labels")
                 or loaded_pf["profile"].get("expertise_matrix") or [])
    top_p = postings[:30]
    # Distinctive-facet background: the mean facet similarity across tonight's
    # top postings, so _facet_matches surfaces what sets each role apart rather
    # than the candidate's generic infra facets that match everything (2026-07-12).
    facet_bg = _facet_background(
        [p.get("embedding") for p in top_p if p.get("embedding") is not None],
        pf_facets)
    name_by_org, text_by_doc = {}, {}
    if top_p:
        qm = ",".join("?" for _ in top_p)
        name_by_org = {r["org_key"]: r["display_name"] for r in conn.execute(
            f"SELECT org_key, display_name FROM orgs WHERE org_key IN ({qm})",
            [p["org_key"] for p in top_p])}
        text_by_doc = {r["doc_id"]: r["text"] for r in conn.execute(
            f"SELECT doc_id, text FROM docs WHERE doc_id IN ({qm})",
            [p.get("doc_id") for p in top_p])}

    open_rows = []           # computed once, rendered twice (queue + intel)
    for rank_i, p in enumerate(postings[:30], 1):
        ex = p.get("extra", {})
        days_open = int(p.get("days_open") or 0)
        gflags = set(ex.get("ghost_flags") or [])
        open_tag = f"{days_open}d" + (
            " LONG-OPEN" if days_open >= 45 and ex.get("provider") != "usajobs"
            and "unmaintained_45d" not in gflags else "")
        if ex.get("close_date"):
            open_tag = f"closes {ex['close_date']}"
        reposts = int(ex.get("repost_count") or 0)
        kind = ex.get("repost_kind") or ("revised" if reposts else None)
        if ex.get("repost_mill") or kind == "evergreen":
            open_tag += " EVERGREEN"
        elif kind == "churn":
            open_tag += f" CHURN({int(ex.get('repost_gap_days') or 0)}d gap)"
        elif kind == "revised":
            open_tag += f" REPOST×{reposts}" if reposts > 1 else " REPOST"
            if ex.get("salary_up"):
                open_tag += " SALARY-RAISED"
        # GHOST (= no queue slot; both skip sites match the tag string) only
        # on the strong tells - evergreen title / PERM boilerplate. The soft
        # heuristics stay VISIBLE as advisory tags but keep their queue slot
        # (scoring already down-weights them ×0.9/×0.8; the _ghost_flags
        # docstring promises "nothing is silently dropped"): wide_salary_band
        # alone buried a 0.93-align day-1 posting (AfterQuery 2026-08-28 -
        # startup pay-for-seniority bands routinely exceed the 50% spread).
        if gflags & {"evergreen_title", "perm_language"}:
            open_tag += " GHOST"
        else:
            if "wide_salary_band" in gflags:
                open_tag += " WIDE-BAND"
            if "unmaintained_45d" in gflags:
                open_tag += " UNMAINTAINED"
        if ex.get("ghost_risk"):
            # org-level: most of this org's postings sit open > 60 days
            # without closing (see _org_ghost_stats) - scored x0.7, kept.
            _gr = ex["ghost_risk"]
            open_tag += (f" GHOST-RISK({int(100 * _gr.get('long_share', 0))}% "
                         f"of {_gr.get('n')} open>60d)")
        if ex.get("stretch"):
            open_tag += f" {ex['stretch']}"
        if ex.get("clearance_sponsor"):
            open_tag += " CLEARANCE-PATH"
        if ex.get("hard_constraints"):
            open_tag += " HARD-REQ(" + "; ".join(ex["hard_constraints"]) + ")"
        if ex.get("substance_gap"):
            open_tag += " GAP(" + "; ".join(ex["substance_gap"]) + ")"
        if ex.get("desc_unfetched"):
            # Honest-uncertainty tag: the swarm never saw this posting's
            # requirements - read them yourself before trusting the score.
            open_tag += " REQS-UNSEEN"
        if _WETLAB_RE.search(p.get("title") or ""):
            open_tag += " WET-LAB"
        if ex.get("provider") == "usajobs":
            open_tag += " FEDERAL"
        if _PRIORITY_LANE_RE.search(p.get("title") or ""):
            open_tag += " PRIORITY-LANE"
        if ex.get("lane"):
            open_tag += f" LANE:{ex['lane']}"
        if _OFF_TARGET_TITLE_RE.search(p.get("title") or ""):
            open_tag += " OFF-TARGET"
        if ex.get("taste"):
            # taste_boost > 1: close to a role you liked (or to your own
            # why-note) - the visible receipt that liking a card did something
            open_tag += " YOUR-STYLE"
        title = (p["title"] or "").strip()
        # Label prefix mirrors the scoring branch (intern first): an internship
        # is tagged INTERN:, not SENIOR: (2026-07-13 audit fixed the mislabel).
        if _INTERN_RE.search(p["title"] or ""):
            title = "INTERN: " + title
        elif _EARLY_RE.search(p["title"] or ""):
            pass  # early-career: boosted in scoring, no warning prefix
        elif _SENIOR_RE.search(p["title"] or ""):
            title = "SENIOR: " + title
        comp = ex.get("salary")
        comp_short = comp
        if not comp:
            prior = swarm_db.salary_prior(conn, p["org_key"])
            comp = f"~${prior[0]:,.0f} (H-1B median, n={prior[1]})" if prior else "-"
            comp_short = f"~${prior[0] / 1000:,.0f}K est." if prior else "-"
        open_rows.append({
            "rank": rank_i, "score_pre": p.get("score_pre_rerank"),
            "rerank_pos": p.get("rerank_pos"), "geo_ok": True,
            "score": p["score"], "align": p["align"], "title": title,
            "tag": open_tag, "loc": ex.get("location") or "-",
            "comp": comp, "comp_short": comp_short,
            "provider": ex.get("provider", "link"), "url": p["url"],
            "org_key": p["org_key"], "doc_id": p.get("doc_id"),
            "days_open": round(float(p.get("days_open") or 0.0), 1),
            "org": name_by_org.get(p["org_key"]) or p["org_key"],
            "excerpt": _posting_excerpt(
                text_by_doc.get(p.get("doc_id")) or "", title),
            "fit": _facet_matches(p.get("embedding"), pf_facets, exp_names,
                                  bg=facet_bg),
        })

    # Weekly programs digest (Mondays, or when the file is > 7 days old):
    # fellowships / residencies / short contracts never take a daily slot.
    try:
        _porgs = list({p["org_key"] for p in live_programs + long_open})
        _pnames = {}
        if _porgs:
            _pq = ",".join("?" for _ in _porgs)
            _pnames = {r["org_key"]: r["display_name"] for r in conn.execute(
                f"SELECT org_key, display_name FROM orgs WHERE org_key IN ({_pq})",
                _porgs)}
        weekly_path = _write_programs_weekly(
            REPORTS_DIR, live_programs, long_open, tboards, _pnames)
        if weekly_path:
            print(f"[Programs] weekly digest -> {weekly_path} "
                  f"({len(live_programs)} live program postings)")
        # The dashboard sync copies only dated run dirs, so every run carries
        # a copy of the current digest next to REVIEW_QUEUE.md.
        _root_digest = os.path.join(REPORTS_DIR, "PROGRAMS_WEEKLY.md")
        if os.path.exists(_root_digest):
            shutil.copy2(_root_digest, os.path.join(out_dir, "PROGRAMS_WEEKLY.md"))
    except Exception as e:      # noqa: BLE001 - digest is best-effort
        print(f"WARN [Programs] weekly digest skipped: {e}")
    # Skip tags matched as whole tokens: "GHOST" (strong per-posting tells)
    # must not also catch the advisory org-level "GHOST-RISK(...)" tag.
    # Geography is already enforced on the pool (US-only, _posting_gate);
    # rows carry geo_ok=True because a bare-"Remote" row may have passed on
    # BODY evidence that a location-only re-check can't see.
    queue_rows = [r for r in open_rows
                  if not _SKIP_TAG_RE.search(r["tag"])
                  and (r.get("geo_ok") or _geo_display_ok(r["loc"]))][:12]
    # assembled now, appended to the queue AFTER the digest: memos (email
    # someone) are the primary channel, applications come second
    open_q_lines: list = []
    if queue_rows:
        open_q_lines += [
            "", f"## Direct openings - top {len(queue_rows)}, "
            "US + US-remote only", "",
            "*Straight from company ATS boards, seen in each board's latest "
            "fetch. Hard-filtered before ranking: non-US, senior/manager, "
            "intern, recruiter, sales, bench, 5+ years, > "
            f"{int(_LONG_OPEN_EXCLUDE_DAYS)} days old. Fellowships/residencies "
            "go to the weekly [programs digest](PROGRAMS_WEEKLY.md). "
            + ("Score already includes the LLM re-rank (±"
               f"{int(_RERANK_WEIGHT * 100)}%), so rows are in score order; "
               if _RERANK_MODE == "blend" else
               "The top rows are ordered by rank fusion of the score and the "
               f"LLM re-rank (LLM weight {_RERANK_FUSE_A:.0%}); scores are "
               "re-dealt so rows stay in score order; ") +
            "the funnel is in [INTEL.md](INTEL.md).*", "",
            "| # | Score | Role | Open | Where | Comp | Apply |",
            "|---|-------|------|------|-------|------|-------|",
        ]
        for qi, r in enumerate(queue_rows, 1):
            open_q_lines.append(
                f"| {qi} | {_fmt(r['score'])} | **{r['org']}** — {r['title']} | "
                f"{r['tag']} | {_loc_short(r['loc'])} | {r['comp_short']} | "
                f"[{r['provider']}]({r['url']}) |")
        if live_programs:
            open_q_lines += [
                "", f"*{len(live_programs)} live fellowship/residency/contract "
                "posting(s) held for the weekly "
                "[programs digest](PROGRAMS_WEEKLY.md).*"]
    else:
        open_q_lines += [
            "", "## Direct openings", "",
            "_Nothing US-based cleared the gates tonight - the funnel and "
            "the full table are in [INTEL.md](INTEL.md)._",
        ]

    intel_lines += ["", "## Direct openings - gate funnel", "", gate_line,
                    ""]
    intel_lines += [
        "", "## Direct openings - full table", "",
        "Score = fit × repost-forensics × ghost-flags × clearance × seniority "
        "× H-1B demand × freshness decay. Tags: LONG-OPEN = 45+ days but "
        "still maintained "
        "(ambiguous: could be hard-to-fill, could be drifting toward ghost - "
        "and decayed hard by the freshness term). REPOST = pulled and re-listed with "
        "changes (failed to fill; SALARY-RAISED = they raised the offer - "
        "apply immediately). EVERGREEN = perpetual pipeline ad (skip). CHURN = "
        "re-listed after a long gap (the last hire left - research the "
        "employer). GHOST = suspect posting (evergreen "
        "title / PERM visa-compliance ad - skipped). WIDE-BAND = salary "
        "spread >50% (advisory; common at startups). UNMAINTAINED = no "
        "content update in 45+ days (advisory). CLEARANCE-PATH = "
        "employer sponsors a first security clearance (US-citizen edge: far "
        "fewer applicants, $10-45k premium once cleared). SENIOR = "
        "senior-flagged title. REQS-UNSEEN = the posting's full text was "
        "never fetched (title-only doc): the fit score and every "
        "requirements gate ran blind - open the ad and read it before "
        "trusting the rank. WET-LAB = bench-primary title, demoted by "
        "stated preference (computational roles only; the bench years "
        "still COUNT toward lab-experience reqs on computational roles). "
        "Posting age decays the score toward a floor (never a boost - old "
        "postings skew ghost, 2026 evidence). Fit is the slate percentile "
        "of profile alignment, not a raw cosine.",
        "",
        "Score includes the re-rank blend; Pre = score before it, LLM# = "
        "the re-rank's own position.",
        "",
        "| # | Score | Pre | LLM# | Fit | Role | Open | Location | Comp | Apply |",
        "|---|-------|-----|------|-----|------|------|----------|------|-------|",
    ]
    for r in open_rows:
        intel_lines.append(
            f"| {r['rank']} | {r['score']:.3f} | {_fmt(r.get('score_pre'), 3)} | "
            f"{r.get('rerank_pos') or '-'} | {r['align']:.3f} | {r['title']} | "
            f"{r['tag']} | {r['loc']} | {r['comp']} | "
            f"[{r['provider']}]({r['url']}) |")
    if not open_rows:
        intel_lines.append("_No live postings cleared the gates tonight._")

    # ---- Fresh capital: Form D raises this week - hiring in 30-90 days -----
    raises = swarm_db.recent_docs_by_source(conn, ("formd",), days=8)

    def _sold(r):
        try:
            return float(r.get("extra", {}).get("total_sold") or 0)
        except (TypeError, ValueError):
            return 0.0
    raises.sort(key=_sold, reverse=True)
    intel_lines += ["", "## Fresh capital (SEC Form D, last 8 days) - hiring follows money", ""]
    for r in raises[:20]:
        execs = ", ".join(r.get("contacts", {}).get("executives", [])[:3])
        intel_lines.append(f"- [{r['title'][:100]}]({r['url']}) - execs: {execs or 'n/a'}")
    if not raises:
        intel_lines.append("_No relevant Form D filings this week._")

    # ---- Pre-posting window: raised 21-150 days ago, not hiring YET --------
    # Red-team retiming (1d): capital deploys into hiring 60-120 days AFTER a
    # round closes, and day-of-announcement outreach lands in the lowest-
    # converting cohort (everyone pitches on the press release). The window
    # opens ~3 weeks post-filing and stays open while no postings exist.
    pre = conn.execute(
        "SELECT o.display_name, d.org_key, d.title, d.url, d.extra "
        "FROM docs d JOIN orgs o ON o.org_key = d.org_key "
        "WHERE d.source = 'formd' "
        "AND d.added_at <  datetime('now', '-21 days') "
        "AND d.added_at >= datetime('now', '-150 days') "
        "AND NOT EXISTS (SELECT 1 FROM docs p WHERE p.org_key = d.org_key "
        "  AND p.source = 'ats_jobs' "
        "  AND COALESCE(p.last_seen_at, p.added_at) >= datetime('now', '-4 days')) "
        "ORDER BY d.added_at DESC"
    ).fetchall()
    seen_pre, pre_rows = set(), []
    for r in pre:
        if r["org_key"] in seen_pre:
            continue
        seen_pre.add(r["org_key"])
        try:
            sold = float(json.loads(r["extra"] or "{}").get("total_sold") or 0)
        except (TypeError, ValueError):
            sold = 0.0
        pre_rows.append((sold, r))
    pre_rows.sort(key=lambda t: t[0], reverse=True)
    intel_lines += [
        "", "## Pre-posting window (raised 3 weeks to 5 months ago, "
        "no live openings)", "",
        "Money in the bank, roles still undefined, and the day-of-announcement "
        "pitch flood is over. Capital converts to hiring 60-120 days after a "
        "round - this is where the ghost-role pitch converts best.", "",
    ]
    for sold, r in pre_rows[:12]:
        amt = f"${sold:,.0f} raised" if sold else "amount undisclosed"
        intel_lines.append(f"- **{r['display_name'][:60]}** - {amt} · [filing]({r['url']})")
    if not pre_rows:
        intel_lines.append("_Every recent raiser already has live postings._")

    # ---- Phase transitions: sponsor's FIRST Phase III in the corpus --------
    # A first Phase III is when biostatistics headcount scales, months before
    # any posting exists - the regime change that matters for an MS Stats.
    p3 = conn.execute(
        "SELECT o.display_name, d.org_key, d.title, d.url, d.date "
        "FROM docs d JOIN orgs o ON o.org_key = d.org_key "
        "WHERE d.source = 'clinicaltrials' AND d.extra LIKE '%PHASE3%' "
        "AND d.added_at >= datetime('now', '-8 days') "
        "AND NOT EXISTS (SELECT 1 FROM docs d2 WHERE d2.org_key = d.org_key "
        "  AND d2.source = 'clinicaltrials' AND d2.extra LIKE '%PHASE3%' "
        "  AND d2.added_at < d.added_at)"
    ).fetchall()
    if p3:
        intel_lines += [
            "", "## First Phase III (sponsor entering pivotal trials) - "
            "biostat hiring follows in 3-6 months", "",
        ]
        seen_p3 = set()
        for r in p3:
            if r["org_key"] in seen_p3:
                continue
            seen_p3.add(r["org_key"])
            intel_lines.append(
                f"- **{r['display_name'][:60]}** - [{r['title'][:90]}]({r['url']}) "
                f"({r['date'] or 'date n/a'})")

    # ---- Phase II readouts: the go/no-go that precedes biostat hiring ------
    p2 = conn.execute(
        "SELECT o.display_name, d.org_key, d.title, d.url, d.date, d.extra "
        "FROM docs d JOIN orgs o ON o.org_key = d.org_key "
        "WHERE d.source = 'ct_event' "
        "AND d.added_at >= datetime('now', '-14 days') "
        "ORDER BY d.date DESC"
    ).fetchall()
    if p2:
        intel_lines += [
            "", "## Phase II readouts (completed / stopped recruiting, last 14 "
            "days) - funding catalyst + biostat hiring in 3-6 months", "",
        ]
        seen_p2 = set()
        for r in p2:
            if r["org_key"] in seen_p2:
                continue
            seen_p2.add(r["org_key"])
            status = json.loads(r["extra"] or "{}").get("status", "")
            intel_lines.append(
                f"- **{r['display_name'][:60]}** - [{r['title'][:90]}]({r['url']}) "
                f"({status}, {r['date'] or 'date n/a'})")

    # ---- Layoff radar: WARN filings - avoid the filers, court the rivals ---
    warn_rows = conn.execute(
        "SELECT o.display_name, d.title, d.url, d.date, d.extra "
        "FROM docs d JOIN orgs o ON o.org_key = d.org_key "
        "WHERE d.source = 'warn' AND d.added_at >= datetime('now', '-21 days') "
        "ORDER BY d.date DESC"
    ).fetchall()
    if warn_rows:
        by_industry: dict = {}
        for r in warn_rows:
            ex_w = json.loads(r["extra"] or "{}")
            by_industry.setdefault(ex_w.get("industry") or "Unclassified", []).append((r, ex_w))
        intel_lines += [
            "", "## Layoff radar (WARN filings, last 21 days)", "",
            "Memos to these orgs are auto-suppressed for 90 days (they're "
            "shrinking). The play is the OTHER side: their competitors just "
            "gained market share and freed-up talent budget - and their "
            "laid-off teams' employers-of-choice are about to get flooded, "
            "so move fast on anything you already have in flight nearby.", "",
        ]
        for industry, rows_i in sorted(by_industry.items(),
                                       key=lambda kv: -len(kv[1]))[:6]:
            intel_lines.append(f"**{industry}**")
            for r, ex_w in rows_i[:5]:
                n_aff = ex_w.get("employees_affected")
                loc = ", ".join(x for x in (ex_w.get("city"), ex_w.get("state")) if x)
                intel_lines.append(
                    f"- {r['display_name'][:55]} - {n_aff or '?'} affected "
                    f"({loc or 'n/a'}, {r['date'] or 'n/a'}) · "
                    f"[source]({ex_w.get('source_url') or r['url']})")
            intel_lines.append("")

    # ---- Expansion radar: companies legally registering in NY --------------
    # A foreign qualification = expansion into a new state, weeks before any
    # local posting. Corpus-tracked orgs first (we already know they fit),
    # then fresh names that smell like the candidate's sectors.
    sos_rows = conn.execute(
        "SELECT o.display_name, d.org_key, d.title, d.date, d.extra, "
        "  (SELECT COUNT(*) FROM docs d2 WHERE d2.org_key = d.org_key "
        "   AND d2.source NOT IN ('sos_ny', 'sos_co')) AS n_other_docs "
        "FROM docs d JOIN orgs o ON o.org_key = d.org_key "
        "WHERE d.source IN ('sos_ny', 'sos_co') "
        "AND d.added_at >= datetime('now', '-14 days') "
        "ORDER BY n_other_docs DESC, d.date DESC"
    ).fetchall()
    if sos_rows:
        _SECTOR_NAME_RE = re.compile(
            r"\b(AI|LABS?|BIO\w*|THERAPEUTIC|GENOMIC|DATA|ANALYTIC|ROBOTIC|"
            r"QUANT|CAPITAL|TECHNOLOG|COMPUT|INTELLIGEN|SCIENCE)\b", re.I)
        tracked = [r for r in sos_rows if r["n_other_docs"] > 0]
        fresh = [r for r in sos_rows if r["n_other_docs"] == 0
                 and _SECTOR_NAME_RE.search(r["display_name"] or "")]
        if tracked or fresh:
            intel_lines += [
                "", "## Expansion radar (new NY / CO registrations, last 14 days)", "",
                "A foreign-qualification filing = legally gearing up to operate "
                "(and hire) in that state, weeks before postings exist. Colorado "
                "doubles as the quantum-hub watch (Boulder/Denver).", "",
            ]
            for r in tracked[:8]:
                ex_s = json.loads(r["extra"] or "{}")
                intel_lines.append(
                    f"- **{r['display_name'][:55]}** (already in corpus, "
                    f"{r['n_other_docs']} docs) - from {ex_s.get('juris') or '?'}, "
                    f"filed {r['date'] or 'n/a'}")
            for r in fresh[:8]:
                ex_s = json.loads(r["extra"] or "{}")
                intel_lines.append(
                    f"- {r['display_name'][:55]} - from {ex_s.get('juris') or '?'}, "
                    f"filed {r['date'] or 'n/a'} (new name, sector-flavored)")

    # ---- 10-K language shifts: public cos drifting toward ML/data ----------
    tk = conn.execute(
        "SELECT o.display_name, d.url, d.date, d.extra "
        "FROM docs d JOIN orgs o ON o.org_key = d.org_key "
        "WHERE d.source = 'tenk' AND d.added_at >= datetime('now', '-30 days') "
        "AND d.extra LIKE '%ml_term_delta%'"
    ).fetchall()
    tk_rows = []
    for r in tk:
        delta = json.loads(r["extra"] or "{}").get("ml_term_delta")
        if delta is not None and delta > 0:
            tk_rows.append((int(delta), r))
    if tk_rows:
        tk_rows.sort(key=lambda t: t[0], reverse=True)
        intel_lines += [
            "", "## 10-K watch: risk-factor language drifting toward ML/data", "",
            "Public companies whose newest 10-K uses measurably more ML/data "
            "vocabulary than last year's - R&D budget moving toward your field "
            "before postings show it.", "",
        ]
        for delta, r in tk_rows[:10]:
            intel_lines.append(
                f"- **{r['display_name'][:60]}** - +{delta} ML/data mentions YoY "
                f"([filing]({r['url']}), {r['date']})")
    conn.close()

    # ---- Ghost roles: predicted, not-yet-posted positions -------------------
    ghosts = [o for o in shortlist.values() if o.get("predicted_role")]
    ghosts.sort(key=lambda o: o["predicted_role"]["similarity"], reverse=True)
    intel_lines += ["", "## Roles that don't exist yet (predicted from market archetypes)", ""]
    for o in ghosts[:15]:
        g = o["predicted_role"]
        sal = f", ~${g['market_median_salary']:,.0f}" if g.get("market_median_salary") else ""
        accel = o.get("hiring_accel") or {}
        accel_tag = (f", board growing {accel['slope_per_day']:+.2f} roles/day"
                     if accel.get("slope_per_day", 0) > 0 else "")
        hawkes = o.get("hiring_hawkes") or {}
        burst_tag = (f", HIRING BURST ×{hawkes['burst_ratio']} (Hawkes)"
                     if hawkes.get("burst_ratio", 0) >= 2.0 else "")
        intel_lines.append(
            f"- **{o['display_name'][:50]}** -> *{g['archetype_titles'][0]}* "
            f"(cos={g['similarity']}{sal}{accel_tag}{burst_tag}, regime={o['regime']})"
        )
    if not ghosts:
        intel_lines.append("_Taxonomy still warming up - needs ≥40 postings in the corpus._")

    # ---- Comp observatory: what the market discloses -------------------------
    import ghost_engine
    conn2 = swarm_db.connect()
    comp = ghost_engine.comp_observatory(conn2)
    conn2.close()
    if comp:
        q = comp["quartiles"]
        intel_lines += [
            "", "## Comp observatory (disclosed salaries in the corpus)", "",
            f"{comp['n_disclosed']} postings disclose pay. Quartiles: "
            f"P25 ${q[0]:,} · median ${q[1]:,} · P75 ${q[2]:,} · P90 ${q[3]:,}", "",
            "Top disclosed:",
        ]
        for t in comp["top_postings"]:
            intel_lines.append(f"- ${t['salary']:,} - [{t['title']}]({t['url']}) ({t['board']})")

    # ---- Market signals digest: the intel feeds, distilled for the queue ---
    digest = []
    if raises:
        top3 = []
        for r in raises[:3]:
            name = r["title"].replace("Form D: ", "").split(" raised ")[0]
            top3.append(f"{_wclip(name, 32)} ({_abbr_money(_sold(r))})")
        more = f", +{len(raises) - 3} more" if len(raises) > 3 else ""
        digest.append(f"- **Fresh capital** ({len(raises)} raises; hiring "
                      f"follows in 30-90 days): {', '.join(top3)}{more}")
    if pre_rows:
        names = ", ".join(r["display_name"][:32] for _, r in pre_rows[:3])
        more = f", +{len(pre_rows) - 3} more" if len(pre_rows) > 3 else ""
        digest.append(f"- **Pre-posting window** ({len(pre_rows)} funded orgs "
                      f"with no live openings - the best cold-outreach slot): "
                      f"{names}{more}")
    bursts = [o for o in ghosts
              if (o.get("hiring_hawkes") or {}).get("burst_ratio", 0) >= 2.0]
    if bursts:
        digest.append("- **Hiring bursts right now:** " + ", ".join(
            f"{o['display_name'][:32]} (×{o['hiring_hawkes']['burst_ratio']})"
            for o in bursts[:4]))
    if tk_rows:
        digest.append("- **R&D budgets drifting toward ML/data (10-K language):** "
                      + ", ".join(f"{r['display_name'][:28]} (+{d})"
                                  for d, r in tk_rows[:3]))
    n_p3 = len({r["org_key"] for r in p3})
    n_p2 = len({r["org_key"] for r in p2})
    if n_p3 or n_p2:
        digest.append(f"- **Biostat channel:** {n_p3} sponsors entered their "
                      f"first Phase III and {n_p2} Phase II readouts landed - "
                      "biostat hiring follows in 3-6 months")
    if warn_rows:
        digest.append(f"- **Layoff radar:** {len(warn_rows)} WARN filings "
                      "tracked; memos to those orgs are auto-suppressed")
    # Channel order by expected yield: openings first (fresh, real,
    # geo-filtered requisitions), memos second, market color last.
    index_lines += open_q_lines
    index_lines += [""] + memo_q_lines
    if digest:
        index_lines += [
            "", "## Market signals this week - the 30-second version", "",
            *digest,
        ]

    # ---- ARTIFACT_BRIEFS.md: proof-of-work nominations ----------------------
    briefs, apps = [], []      # also feed ITEMS.json (the dashboard inbox)
    if state.get("artifact_path") and os.path.exists(state["artifact_path"]):
        with open(state["artifact_path"]) as f:
            briefs = json.load(f)["briefs"]
        if briefs:
            brief_lines = [
                "# Proof-of-Work Artifact Briefs", "",
                "The swarm found these problems in public documents and planned a "
                "≤2-day artifact for each. **Backtrace the provenance chain first** "
                "(every VERIFIED quote links to the exact source document), build the "
                "artifact yourself on the cluster, and only then send the email - "
                "it opens with work already done, not a request. Never send an "
                "email whose claims you haven't personally verified and built.", "",
            ]
            for b in briefs:
                org = shortlist.get(b["org_key"], {})
                audit = audits.get(b["org_key"], {})
                brief_lines.append(_brief_markdown(b, org or
                                                   {"display_name": b["organization"],
                                                    "evidence": []}, audit))
                if b.get("scaffold_md"):
                    scaffold_name = f"SCAFFOLD_{b['org_key'][:40]}.md"
                    with open(os.path.join(out_dir, scaffold_name), "w") as f:
                        f.write(b["scaffold_md"])
                    brief_lines.append(
                        f"**Project spec ready:** [{scaffold_name}]"
                        f"({scaffold_name}) - the provenance, the what-to-"
                        "build description, and the success criteria; the "
                        "design and all the code are yours.\n")
            with open(os.path.join(out_dir, "ARTIFACT_BRIEFS.md"), "w") as f:
                f.write("\n".join(brief_lines))
            index_lines += ["", f"**Proof-of-work briefs:** "
                            f"[ARTIFACT_BRIEFS.md](ARTIFACT_BRIEFS.md) "
                            f"({len(briefs)} nominated - the highest-leverage "
                            f"hours this report offers)"]

    # ---- Entity hygiene: orgs sharing one website domain --------------------
    conn_m = swarm_db.connect()
    dup_groups = swarm_db.suggest_domain_merges(conn_m)
    conn_m.close()
    if dup_groups:
        intel_lines += [
            "", "## Possible duplicate orgs (same website domain)", "",
            "One company split across name variants dilutes its trajectory and "
            "evidence. Review, then fold: `python3 js_review.py merge <keep> <absorb>`", "",
        ]
        for domain, orgs in dup_groups[:8]:
            names = " · ".join(f"`{k}` ({n[:30]})" for k, n in orgs[:4])
            intel_lines.append(f"- **{domain}**: {names}")

    stats = state.get("run_stats", {})
    intel_lines += ["", "## Run stats", "", f"```json\n{json.dumps(stats, indent=2)}\n```"]

    # ---- APPLICATIONS.md: forged materials for the top direct openings ------
    if state.get("application_path") and os.path.exists(state["application_path"]):
        with open(state["application_path"]) as f:
            apps = json.load(f)["applications"]
        app_lines = [
            "# Application Materials - tailored per posting", "",
            "Everything below is a DRAFT grounded only in your profile documents. "
            "Fill every `[ADD REAL NUMBER: ...]` prompt with the true figure (or cut "
            "the claim), check the honest keyword gaps, then submit personally.", "",
        ]
        for a in apps:
            app_lines += [
                f"## {a['posting_title']}",
                f"align={a.get('align', 0):.3f} · open {int(a.get('days_open') or 0)}d · "
                f"{a.get('location') or '-'} · "
                f"{a.get('salary') or 'salary undisclosed'} · [posting]({a['url']})", "",
                "**Application note (edit, then paste into the portal):**", "", "```",
                a.get("note", ""), "```", "",
            ]
            app_lines += [
                "**Resume bullets rewritten for this posting:**",
            ]
            for b in a.get("resume_bullets", []):
                app_lines.append(f"- *{b.get('theme', '')}* -> {b.get('bullet', '')}")
            app_lines += [
                "",
                f"**Keywords you can honestly claim:** {', '.join(a.get('keywords_matched', [])) or '-'}",
                f"**Honest gaps (don't fake these):** {', '.join(a.get('keywords_missing', [])) or 'none'}",
            ]
            topics = a.get("likely_interview_topics") or []
            if topics:
                app_lines += ["", "**Likely interview topics (prep here first):**"]
                app_lines += [f"- {t}" for t in topics]
            app_lines += ["", "---", ""]
        with open(os.path.join(out_dir, "APPLICATIONS.md"), "w") as f:
            f.write("\n".join(app_lines))
        index_lines += ["", f"**Tailored application materials:** [APPLICATIONS.md](APPLICATIONS.md) "
                        f"({len(apps)} postings)"]

    # Resume audit retired 2026-07-08 (hosted-model review replaced it).

    # ---- Config suggestions (regenerated whenever profile documents change) -
    cfg_src = os.path.join(PROFILE_CACHE, "CONFIG_SUGGESTIONS.md")
    if os.path.exists(cfg_src):
        with open(cfg_src) as f:
            cfg_text = f.read()
        with open(os.path.join(out_dir, "CONFIG_SUGGESTIONS.md"), "w") as f:
            f.write(cfg_text)
        index_lines += ["**Search-vocabulary suggestions for the new profile:** "
                        "[CONFIG_SUGGESTIONS.md](CONFIG_SUGGESTIONS.md) - review "
                        "and paste accepted keys into job_swarm_config.json"]

    # ---- ITEMS.json: the structured feed behind the dashboard inbox ---------
    # One entry per thing the human could DO tonight. The md files above are
    # the archive/evidence layer; this is the interface contract.
    app_by_url = {a.get("url"): a for a in apps if a.get("url")}
    items = []
    for i, memo in enumerate(memos, 1):
        org = shortlist.get(memo["org_key"], {})
        audit = audits.get(memo["org_key"], {})
        leads = [ld["name"] for ld in (tech_leads.get(memo["organization"]) or [])]
        summary = " ".join(str(audit.get("bottleneck_diagnosis", "")).split())
        items.append({
            "id": f"memo:{memo['org_key']}", "kind": "email",
            "lane": "warm", "artifact_depth": "none",
            "org_key": memo["org_key"], "org": memo["organization"],
            "title": f"Email {memo['organization']}",
            "summary": summary,
            "angle": " ".join(str(audit.get("intervention_vector", "")).split()),
            "contacts": memo.get("contacts") or {}, "people": leads,
            "align": memo.get("alignment_score"), "prescore": org.get("prescore"),
            "regime": org.get("regime"),
            "explore": memo.get("chosen_by") == "explore",
            "dossier": f"{i:02d}_{memo['org_key'][:40]}.md",
        })
    for r in open_rows:
        if _SKIP_TAG_RE.search(r["tag"]) \
                or not (r.get("geo_ok") or _geo_display_ok(r["loc"])):
            continue
        a = app_by_url.get(r["url"])
        items.append({
            "id": "open:" + hashlib.sha1(r["url"].encode()).hexdigest()[:12],
            "kind": "apply", "lane": "breadth",
            "freshness_days": r.get("days_open"),
            "org_key": r["org_key"], "doc_id": r.get("doc_id"),
            "org": r.get("org"),
            "title": r["title"],
            "summary": (f"{r['loc']} · {r['comp']} · {r['tag']}"
                        + (f"\n{r['excerpt']}" if r.get("excerpt") else "")),
            "angle": r.get("fit") or None,
            "url": r["url"], "provider": r["provider"],
            "score": round(float(r["score"]), 3),
            "rank": r.get("rank"),
            # full posting text rides the card so the dashboard's tailored-
            # resume button has the real requirements to work from (Workday etc.
            # are JS-rendered, so a live fetch from the dashboard host would come back empty)
            "posting_text": (text_by_doc.get(r.get("doc_id")) or "")[:6000] or None,
            "draft": a.get("note") if a else None,
            "app": ({"note": a.get("note"),
                     "bullets": a.get("resume_bullets"),
                     "topics": a.get("likely_interview_topics"),
                     "gaps": a.get("keywords_missing")} if a else None),
        })
    for b in briefs:
        plan = b.get("artifact_plan") or {}
        items.append({
            "id": f"brief:{b['org_key']}", "kind": "build",
            "lane": "deep", "artifact_depth": "deep",
            "scaffold": (f"SCAFFOLD_{b['org_key'][:40]}.md"
                         if b.get("scaffold_md") else None),
            "org_key": b["org_key"], "org": b.get("organization"),
            "title": f"Build for {b.get('organization')}: "
                     f"{b.get('title', 'proof-of-work artifact')}",
            "summary": (" ".join(str(b.get("problem_statement", "")).split())
                        + " THE BUILD: "
                        + " ".join(str(plan.get("goal", "")).split())),
            "angle": " ".join(str(plan.get("goal", "")).split()),
            "hours": plan.get("estimated_hours"),
            "dossier": "ARTIFACT_BRIEFS.md",
            "section": b.get("organization"),
        })
    # Find-contact chores (audit M2): high-scoring orgs the slot gate held
    # back for want of an address. The playbook is the 2026 contact-discovery
    # research; a found address re-enters via a check-in.
    for c in contact_chores:
        site = f" Start at {c['website']}." if c.get("website") else ""
        items.append({
            "id": f"chore:contact:{c['org_key']}", "kind": "chore",
            "lane": "warm",
            "org_key": c["org_key"], "org": c["org"],
            "title": f"Find a contact at {c['org']}",
            "summary": ((f"What they do: {c['what']} " if c.get("what") else "")
                        + f"Scores high (align {_fmt(c.get('align'))}) but "
                        f"publishes no email.{site} Playbook: guess "
                        "first.last@/first@ on their domain and SMTP-verify "
                        "(MillionVerifier); check GitHub commit emails "
                        "(append .patch to any commit URL); Prospeo on "
                        "LinkedIn. Found one? Say it in a check-in "
                        "('contact for this org is a@b.com') and tomorrow's "
                        "run drafts the memo."),
        })
    # Referral pass (audit lens 5): a referral converts to interview at
    # roughly 10x a cold application - manufacture one before applying.
    if queue_rows:
        conn_rn = swarm_db.connect()
        top_orgs = []
        for r in queue_rows[:3]:
            row = conn_rn.execute("SELECT display_name FROM orgs WHERE org_key = ?",
                                  (r["org_key"],)).fetchone()
            name = (row["display_name"] if row else r["org_key"])
            if name not in top_orgs:
                top_orgs.append(name)
        conn_rn.close()
        items.append({
            "id": f"chore:referral:{run_date}", "kind": "chore",
            "lane": "warm",
            "title": "Referral pass for tonight's top applications",
            "summary": (f"Before applying to {', '.join(top_orgs)}: search "
                        "LinkedIn's UGA alumni filter and the UGA Mentor "
                        "Program for someone inside. Ask for a 15-minute "
                        "chat, not a referral - alumni reply at ~40-45% and "
                        "about 1 in 5 chats turns into a referral, worth "
                        "~10x a cold application."),
        })
    # Standing one-time setup chores: fixed ids, so a single 'done' decision
    # greys them forever while they keep re-emitting until acted on.
    items.append({
        "id": "chore:setup:verifier", "kind": "chore", "lane": "ops",
        "title": "One-time: create an email-verifier account",
        "summary": ("MillionVerifier (~$0.45-1.50/1k, credits never expire) "
                    "or Clearout. Every outreach address gets SMTP-verified "
                    "before sending: at 10 emails/week a single bounce is a "
                    "10% bounce rate, which mailbox providers read as spam."),
    })
    items.append({
        "id": "chore:setup:ugamentor", "kind": "chore", "lane": "ops",
        "title": "One-time: join the UGA Mentor Program",
        "summary": ("3,500+ registered alumni searchable by industry, with a "
                    "built-in low-friction 'Quick Chat' ask - the cheapest "
                    "referral machine available to a UGA graduate."),
    })
    if os.path.exists(cfg_src):
        items.append({"id": f"chore:config:{run_date}", "kind": "chore",
                      "lane": "ops",
                      "title": "Review swarm vocabulary suggestions",
                      "summary": "Search-term proposals derived from your "
                                 "profile - approve into job_swarm_config.json.",
                      "dossier": "CONFIG_SUGGESTIONS.md"})
    # ---- Nightly people-finding Deep Research prompt (deliverable c) --------
    # Targets = tonight's memo orgs first, then the top direct-opening orgs -
    # exactly the orgs where a named human unlocks or strengthens outreach.
    dr_targets = [m["organization"] for m in memos] + [
        r["org"] for r in open_rows[:12]]
    dr_prompt = _jobs_people_research_prompt(dr_targets, run_date)
    dr_path = os.path.join(out_dir, "DEEP_RESEARCH_PROMPT.md")
    if os.path.exists(dr_path):   # same-day rerun: keep the earlier homework
        stamp = datetime.fromtimestamp(os.path.getmtime(dr_path)).strftime("%H%M%S")
        os.rename(dr_path, os.path.join(out_dir, f"DEEP_RESEARCH_PROMPT_{stamp}.md"))
    with open(dr_path, "w") as f:
        f.write(dr_prompt)
    # Chore card - only while today's paste is still missing (parallels the
    # quant desk). The app clears it when jobs/research/<date>_deepresearch.md
    # lands; research=True marks it as the copy-and-run-in-Gemini card.
    items.append({
        "id": f"chore:research:{run_date}", "kind": "chore", "lane": "ops",
        "title": "Run tonight's people-finding deep research",
        "summary": "Copy the prompt into Gemini Deep Research and paste the "
                   "result back on the jobs tab - it finds named people at "
                   "your top targets for tomorrow's outreach.",
        "dossier": "DEEP_RESEARCH_PROMPT.md", "research": True})

    with open(os.path.join(out_dir, "ITEMS.json"), "w") as f:
        json.dump({"run_date": run_date, "items": items}, f, indent=2)

    intel_path = os.path.join(out_dir, "INTEL.md")
    with open(intel_path, "w") as f:
        f.write("\n".join(intel_lines))

    # ---- Feasible universe: the role-discovery map (2026-07-06 blueprint).
    # Title-agnostic: profile embedding vs posting-requirement-text clusters.
    # One LLM call names the lanes; everything else is CPU arithmetic.
    # Best-effort by design - a discovery failure never costs the queue.
    try:
        import discovery_engine
        conn_u = swarm_db.connect()
        lanes = discovery_engine.build_universe(conn_u, profile_vec, _geo_ok)
        if lanes:
            # Persist centroid+openness so tomorrow's scoring can reward
            # junior-open lanes (this node runs AFTER scoring - the term
            # always reads the previous night's map; lanes are stable).
            swarm_db.set_meta(conn_u, "universe_lanes", json.dumps(
                [{"centroid": ln["centroid"], "openness": ln["openness"]}
                 for ln in lanes]))
            conn_u.commit()
        conn_u.close()
        if lanes:
            names = {}

            # Batched: one 24-lane response is too long for the slow
            # single-stream tier (2xA100 Llama ~5 tok/s blew the 300s HTTP
            # timeout on 2026-07-06 - "named 0/24"). 8 lanes/call keeps each
            # response short and the batches run concurrently.
            async def _name_batch(batch):
                raw = await query_vllm(
                    "You name job-market role families for a candidate-facing "
                    "report. Plain English, no hype, no emojis.",
                    discovery_engine.naming_prompt(batch),
                    max_tokens=1400, schema=discovery_engine.NAMING_SCHEMA)
                named = _extract_json(raw)
                if isinstance(named, list):   # bare array instead of {"lanes": ...}
                    named = {"lanes": named}
                lanes_out = (named or {}).get("lanes", [])
                if not lanes_out:
                    # Two blind nights (07-06/07) - always show WHAT came back.
                    print("WARN [Discovery] naming batch parsed to nothing; "
                          f"response head: {raw[:160]!r}")
                return lanes_out

            batches = [lanes[i:i + 8] for i in range(0, len(lanes), 8)]
            for batch_lanes in await asyncio.gather(
                    *[_name_batch(b) for b in batches]):
                for ln in batch_lanes:
                    if isinstance(ln, dict) and "cluster" in ln:
                        names[int(ln["cluster"])] = ln
            if len(names) < len(lanes):
                print(f"WARN [Discovery] naming calls named {len(names)}/"
                      f"{len(lanes)} lanes - exemplar-title fallback in use")
            universe_md, universe_q = discovery_engine.render(
                lanes, names, run_date)
            with open(os.path.join(out_dir, "FEASIBLE_UNIVERSE.md"), "w") as f:
                f.write(universe_md)
            index_lines += universe_q
    except Exception as e:      # noqa: BLE001 - report must still ship
        print(f"WARN [Discovery] universe map failed: {e}")

    index_path = os.path.join(out_dir, "REVIEW_QUEUE.md")
    with open(index_path, "w") as f:
        f.write("\n".join(index_lines))

    # Rewrite the persistent vim-editable tracker from the updated DB:
    # fresh day counts, tonight's new drafts, follow-ups due at the top.
    import tracker_engine
    conn_t = swarm_db.connect()
    tracker_engine.regenerate(conn_t)
    conn_t.close()

    print(f"[Review] Queue written -> {index_path}")
    return {
        "messages": [{"role": "assistant", "name": "ReviewCompiler",
                      "content": f"Review queue compiled at {index_path} "
                                 f"({len(memos)} dossiers, {len(watch)} watchlist)."}],
        "report_dir": out_dir,
    }


# =====================================================================
# GRAPH CONSTRUCTION
# =====================================================================

workflow = StateGraph(JobSwarmState)
workflow.add_node("profile_loader", profile_loader)
workflow.add_node("trajectory_filter", trajectory_filter)
workflow.add_node("llm_audit", llm_audit)
workflow.add_node("strategy_synthesis", strategy_synthesis)
workflow.add_node("application_forge", application_forge)
workflow.add_node("artifact_nominator", artifact_nominator)
workflow.add_node("compile_review", compile_review)

workflow.add_edge(START, "profile_loader")
workflow.add_edge("profile_loader", "trajectory_filter")
workflow.add_edge("trajectory_filter", "llm_audit")
workflow.add_edge("llm_audit", "strategy_synthesis")
workflow.add_edge("strategy_synthesis", "application_forge")
workflow.add_edge("application_forge", "artifact_nominator")
workflow.add_edge("artifact_nominator", "compile_review")
workflow.add_edge("compile_review", END)

app = workflow.compile()
