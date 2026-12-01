"""
Job Swarm - ATS Shadow Board Engine (Alpha Source 4).

Most companies never post to LinkedIn/Indeed; they post to their own careers
page, which is overwhelmingly powered by a handful of providers that all
expose public, unauthenticated JSON APIs:

    Greenhouse       GET boards-api.greenhouse.io/v1/boards/<slug>/jobs?content=true
    Lever            GET api.lever.co/v0/postings/<slug>?mode=json
    Ashby            GET api.ashbyhq.com/posting-api/job-board/<slug>
    SmartRecruiters  GET api.smartrecruiters.com/v1/companies/<slug>/postings
    Workable         GET apply.workable.com/api/v1/widget/accounts/<slug>?details=true
    Recruitee        GET <slug>.recruitee.com/api/offers/
    Workday          POST <tenant>.<wd>.myworkdayjobs.com/wday/cxs/<tenant>/<site>/jobs

Three feeder streams decide which slugs to hit:
  1. A validated seed list (quant funds, AI labs, biotech, top-of-market tech -
     confirmed live 2026-07-01, several thousand postings).
  2. Every org the swarm's other alpha sources have ever surfaced (except
     orgs known only from low-yield registry feeds): up to 3 slug candidates
     (legal suffix stripped, hyphenated, website stem) are probed against
     greenhouse/ashby/lever, with the outcome cached in SQLite (ats_boards).
     Transient errors are retried next night; dead boards are re-probed on
     the other providers weekly.
  3. The curated target_boards.json (keep list registered as resolved,
     drop[] marked 'dropped' and never polled).

Per board, title-relevant postings are ranked by lane priority and recency
BEFORE the ats_max_per_board cap, and last_seen_at is refreshed for every
posting the board serves (capped or not) so closed roles age out and live
ones don't.

Postings are filtered by title-relevance terms (statistics/quant/ML/research),
salary is extracted when disclosed (Ashby structured comp, Lever ranges, $-regex
otherwise), and each posting becomes a corpus doc - embedded and ranked against
the candidate profile like everything else, then surfaced in the review queue's
"Direct openings" section.

RemoteOK's public JSON feed rides along as a fourth stream for remote roles.
"""

import asyncio
import contextvars
import hashlib
import html
import json
import os
import re
import socket
from datetime import datetime, timedelta, timezone

import aiohttp

import swarm_db

# Per-board cap on one-deeper detail fetches (Workday / SmartRecruiters list
# endpoints carry no descriptions). At 25, 28% of Workday postings were stored
# title-only, so the YoE/PhD gates and the fit embedding never saw their
# requirements (2026-08-24 audit). One extra GET per posting - cheap.
_DETAIL_CAP = int(os.environ.get("JOB_SWARM_DETAIL_CAP", "60"))

# =========================================================================
# VALIDATED SEED BOARDS (probed live 2026-07-01; misses cost one 404)
# =========================================================================

SEED_BOARDS = {
    "greenhouse": [
        # Quant / prop trading (highest starting comp; brutal interviews+hours)
        # 2026-08-25 slug audit: half these boards had returned ZERO jobs
        # since 2026-07-01 - the original slugs were guesses registered as
        # 'resolved' without validation. Corrected slugs verified live:
        "imc", "akunacapital", "jumptrading", "towerresearchcapital",
        "optiverus", "squarepointcapital", "point72", "virtu",
        "drweng",                    # DRW (was "drw" - dead)
        "wehrtyou",                  # Hudson River Trading (was "hudsonrivertrading")
        "radixuniversity",           # Radix campus board (was "radixtrading")
        "xtxmarketstechnologies",    # XTX (was "xtxmarkets")
        "fiveringsllc",              # Five Rings (was "fiverings")
        "pdtpartners",               # PDT (was on lever - wrong provider)
        "janestreet",
        # No public JSON board exists (verified 2026-08-25) - need custom
        # fetchers or manual watch, do NOT re-add these dead slugs:
        # citadel, twosigma, sig, gresearch, chicagotradingcompany,
        # headlandstech (all zero since day one).
        "flowtraders", "schonfeld",
        # Quant additions verified live 2026-08-25
        "transmarketgroup",
        # AI labs & ML infrastructure
        "anthropic", "databricks", "scaleai", "openai",
        # ML observability / eval - the single best employer class for a
        # thesis on LLM performance degradation under distribution shift
        "wandb", "arizeai",
        # Biotech / pharma statistics (strong pay, sane hours, MS-Stats demand)
        "recursionpharmaceuticals", "10xgenomics", "modernatx", "tempus",
        "insitro", "benchling", "grailbio",
        # TechBio neolabs (2026 deep-research recon: exact boards confirmed;
        # freshly funded, hire MS-level, PLM paper is the wedge)
        "isomorphiclabs", "profluent", "lilasciences",
        # Top-of-market tech
        "duolingo", "figma", "stripe",
        # Legal tech / eDiscovery AI (2026-08-28; Casepoint itself is on ADP Workforce Now, no public
        # JSON API, watch manually). Slugs verified live this day:
        "everlaw",      # 30 jobs
        "relativity",   # 345 jobs - eDiscovery, Casepoint's closest peer
        "disco",        # 37 jobs - CS Disco (Austin legal tech)
    ],
    "lever": ["palantir",
              # 2026-08-25: mistral emptied (moved off Lever, peak 178 jobs);
              # plaid moved to ashby; voleon is ashby; pdtpartners is
              # greenhouse. Valkyrie verified live:
              "valkyrietrading",
              # ML observability probe candidates
              "fiddler", "rungalileo", "whylabs"],
    "ashby": ["ramp", "notion", "openai", "cursor", "linear", "sierra",
              # LLM-eval probe candidates
              "patronusai", "braintrust",
              # TechBio neolabs (recon-confirmed Ashby boards;
              # evolutionaryscale went 404 2026-08)
              "chaidiscovery", "insitro", "genesis-molecular-ai",
              "cradlebio",
              # 2026-08-25 verified live: provider moves + AI-infra adds
              "voleon", "plaid", "baseten", "lambda", "fireworks",
              # Legal AI (2026-08-28, verified live; harvey is 349 jobs -
              # ats_max_per_board caps the pull)
              "harvey", "ontra", "legora"],
    # New providers: no seeds yet - corpus orgs are slug-probed against them
    "smartrecruiters": [],
    "workable": [],
    "recruitee": [],
    # Workday runs almost all of big pharma, the FFRDCs, and legacy finance -
    # the exact employer class the grant/trial sources score but that
    # Greenhouse-style boards never see. Slug format: 'tenant:wdhost:site'
    # (all triples validated live 2026-07-02; probing can't guess them, so
    # Workday is seeds-only).
    "workday": [
        "novartis:wd3:Novartis_Careers",
        "pfizer:wd1:PfizerCareers",
        "bristolmyerssquibb:wd5:BMS",
        "msd:wd5:SearchJobs",                    # Merck
        "astrazeneca:wd3:Careers",
        "sanofi:wd3:SanofiCareers",
        "takeda:wd3:External",
        "amgen:wd1:Careers",
        "regeneron:wd1:Careers",
        "gilead:wd1:gileadcareers",
        "rand:wd5:External_Career_Site",         # FFRDC - strong WLB channel
        "stjude:wd1:STJUDE",
        "capitalone:wd12:Capital_One",
        "vanguard:wd5:vanguard_external",
        "mastercard:wd1:CorporateCareers",
    ],
}

# Title must contain one of these (lowercase substring) to enter the corpus.
# 2026-08-25 audit: the gate had no "engineer"/"developer"/"trader" terms,
# so a Jane Street "Software Engineer, New Grad" or an HRT "Algo Developer"
# was dropped BEFORE embedding while Platform Engineers ranked as the #1
# feasible lane. Recall-widening is cheap: the embedding, YoE gates, and
# lane-openness term downstream handle precision.
DEFAULT_TITLE_TERMS = [
    "statist", "quant", "machine learning", " ml", "ml ", "data scien",
    "research", "applied scien", "algorithm", "model", "inference",
    "data engineer", "analytics", "actuar", "biostat", "simulation", "ai ",
    "engineer", "developer", "trader", "trading", "software", "platform",
    "infrastructure", "scientist",
    # 2026-09-28 review: bare "Member of Technical Staff" (OpenAI, xAI,
    # Thinking Machines, Reflection...), "Computational Biologist" (bio-ML
    # lane) and Palantir's "Deployment Strategist" (FDE) matched no term.
    "technical staff", "computational", "deployment strat",
]

# Money tokens: "$216,000", "$150k", "$380K", "1500000". The K-suffix branch
# matters at the very top of the market - Ashby comp summaries (OpenAI,
# Cursor, ...) are "$293K - $385K" and the old parser silently dropped them,
# biasing every comp statistic downward.
_MONEY_RE = re.compile(
    r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{2,3}(?:\.\d+)?\s?[kK](?![a-zA-Z])|\d{4,6})")
# Bare "150k-200k" ranges ($-less), common in HN Who-is-Hiring posts.
_BARE_RANGE_RE = re.compile(
    r"(?<![\w$.])(\d{2,3})\s?[kK]\s?[-–—]\s?\$?\s?(\d{2,3})\s?[kK](?![a-zA-Z])")

_PROBE_SEMAPHORE = asyncio.Semaphore(8)
_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) JobSwarmResearch/1.0",
            "Accept": "application/json"}


def _doc_id(provider: str, native: str) -> str:
    return hashlib.sha1(f"ats:{provider}:{native}".encode()).hexdigest()


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


# Corporate suffixes, same list as swarm_db.org_key_from_name (whose
# stripping the old prober ignored: 'Groq LLC' was probed as 'groqllc',
# 5,459 of 8,608 greenhouse miss slugs ended in inc/llc/corp/ltd/co).
_LEGAL_SUFFIX_RE = re.compile(
    r"[\s,.]+(incorporated|corporation|inc|llc|l\.l\.c|ltd|limited|corp|co|"
    r"pbc|plc|gmbh|lp|llp)\.?$", re.I)
_YC_TAG_RE = re.compile(r"\((?:yc|y combinator)\b[^)]*\)", re.I)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)


def _clean_org_name(name: str) -> str:
    """Display name -> bare company name: '(YC W24)' tags, URLs, and trailing
    legal suffixes removed ('Retell AI, Inc. (YC W24)' -> 'Retell AI')."""
    n = html.unescape(name or "")
    n = _YC_TAG_RE.sub(" ", n)
    n = _URL_RE.sub(" ", n)
    n = re.sub(r"\s+", " ", n).strip(" \t-|,;:")
    for _ in range(2):              # 'Foo Holdings, Inc.' / 'Foo Co., Ltd.'
        stripped = _LEGAL_SUFFIX_RE.sub("", n).strip(" ,.")
        if len(_slugify(stripped)) < 3:
            break
        n = stripped
    return n


def _website_stem(website: str):
    """'https://www.oscilar.com/about' -> 'oscilar' (registrable-domain
    label). None for shared hosts, .edu/.gov, and unparseable values."""
    dom = swarm_db.registrable_domain(website or "")
    if not dom:
        return None
    stem = re.sub(r"[^a-z0-9-]", "", dom.split(".")[0])
    return stem or None


def _slug_candidates(org: dict, max_n: int = 3) -> list:
    """Ordered, de-duplicated slug guesses for one org (2026-09-28 audit:
    one bare slugify of the legal name missed Groq, Perplexity, Baseten,
    Retell ('retell-ai'), Oscilar ('Oscilar.com' -> 'oscilarcom')).
      1. compact cleaned name   'Retell AI, Inc.' -> 'retellai'
      2. hyphenated cleaned     -> 'retell-ai'
      3. website domain stem    'https://perplexity.ai' -> 'perplexity'
      4. swarm_db.org_key_from_name (its glued-suffix strip: 'AcmeCorp')
      5. legacy raw slugify     (only if still under max_n)
    Candidates shorter than 3 chars are never probed."""
    raw = org.get("display_name") or ""
    clean = _clean_org_name(raw)
    # A name that is itself a domain ('Oscilar.com') -> use the domain label
    m = re.fullmatch(r"(?i)([a-z0-9][a-z0-9-]*)\.(?:com|ai|io|co|dev|app|net|org|xyz|tech|so|sh|us)", clean.strip())
    if m:
        clean = m.group(1)
    cands = [
        _slugify(clean),
        re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9]+", "-", clean.lower())).strip("-"),
        _website_stem(org.get("website")),
        swarm_db.org_key_from_name(clean) if _slugify(clean) else None,
        _slugify(raw),
    ]
    out = []
    for c in cands:
        if c and len(c.replace("-", "")) >= 3 and c not in out:
            out.append(c)
    return out[:max_n]


def _money_to_num(tok: str) -> float:
    tok = tok.replace(",", "").strip()
    if tok and tok[-1] in "kK":
        return float(tok[:-1]) * 1000.0
    return float(tok)


def salary_values(text) -> list:
    """All plausible annual salary figures in a string, as floats.
    Also used by ghost_engine for archetype medians and comp quartiles."""
    vals = []
    for m in _MONEY_RE.finditer(str(text or "")):
        v = _money_to_num(m.group(1))
        # 401(k) mentions parse as 401000 - never a salary; genuine $401,000
        # offers are rare enough to sacrifice.
        if 30_000 <= v <= 2_000_000 and v != 401_000:
            vals.append(v)
        if len(vals) >= 4:
            break
    if not vals:
        m = _BARE_RANGE_RE.search(str(text or ""))
        if m:
            lo, hi = float(m.group(1)) * 1000, float(m.group(2)) * 1000
            if 30_000 <= lo <= 2_000_000 and hi >= lo:
                vals = [lo, hi]
    return vals


def _extract_salary(text: str):
    """Best-effort salary range from free text; returns 'low - high' string or None."""
    vals = salary_values(text)[:2]
    if not vals:
        return None
    lo = vals[0]
    hi = vals[1] if len(vals) > 1 and vals[1] > vals[0] else None
    return f"${lo:,.0f}" + (f" - ${hi:,.0f}" if hi else "")


# Per-request timeout. The session-wide 600 s total let a single hung probe
# stall discovery for 10 minutes; probes set a short one via this contextvar
# (a ContextVar so the concurrent ingest engines are unaffected).
_REQ_TIMEOUT = contextvars.ContextVar("_REQ_TIMEOUT", default=None)


def _req_kwargs() -> dict:
    t = _REQ_TIMEOUT.get()
    return {"timeout": aiohttp.ClientTimeout(total=t)} if t else {}


async def _fetch(session: aiohttp.ClientSession, url: str):
    async with _PROBE_SEMAPHORE:
        await asyncio.sleep(0.3)
        async with session.get(url, headers=_HEADERS, **_req_kwargs()) as resp:
            if resp.status == 404:
                return None
            resp.raise_for_status()
            return await resp.json(content_type=None)


# =========================================================================
# PER-PROVIDER FETCHERS - normalize to a common posting dict
# =========================================================================

def _clean_html(s: str) -> str:
    """Entity-decode THEN strip tags. Greenhouse serves description HTML
    entity-escaped (sometimes double-escaped), so a bare tag-strip regex was
    a no-op there: 100% of greenhouse docs stored escaped tag soup, ~23% of
    the text cap went to markup, and requirements tails were truncated
    (2026-08-25 audit). Every fetcher must run its description through this
    BEFORE any length cap."""
    s = html.unescape(html.unescape(s or ""))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()


async def fetch_greenhouse(session, slug: str):
    data = await _fetch(session, f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true")
    if data is None:
        return None
    postings = []
    for j in data.get("jobs", []):
        content = _clean_html(j.get("content"))
        postings.append({
            "native_id": f"gh:{slug}:{j.get('id')}",
            "title": j.get("title") or "",
            "location": (j.get("location") or {}).get("name"),
            "url": j.get("absolute_url"),
            # first_published, NOT updated_at: companies touch postings
            # constantly, and every touch was resetting the staleness clock -
            # the hard-to-fill signal and ghost-age heuristics both need
            # the TRUE original publish date (verified live 2026-07-03).
            "date": (j.get("first_published") or j.get("updated_at") or "")[:10] or None,
            "updated_at": (j.get("updated_at") or "")[:10] or None,
            "requisition_id": j.get("requisition_id"),
            "description": content[:6000],
            "salary": _extract_salary(content),
        })
    return postings


async def fetch_lever(session, slug: str):
    data = await _fetch(session, f"https://api.lever.co/v0/postings/{slug}?mode=json")
    if data is None or not isinstance(data, list):
        return None
    postings = []
    for j in data:
        # Lever splits postings: descriptionPlain is the intro blurb (often
        # empty - e.g. Zoox), while responsibilities/QUALIFICATIONS live in
        # `lists`. Without them the YoE/PhD/clearance gates and the fit
        # embedding run on the title alone (2026-08-24 audit).
        desc = j.get("descriptionPlain") or ""
        for sec in j.get("lists") or []:
            body = _clean_html(sec.get("content"))
            desc = f"{desc}\n{sec.get('text') or ''}: {body}".strip()
        salary = None
        sr = j.get("salaryRange") or {}
        if sr.get("min") and sr.get("max"):
            salary = f"${int(sr['min']):,} - ${int(sr['max']):,}"
        created = j.get("createdAt")
        postings.append({
            "native_id": f"lv:{slug}:{j.get('id')}",
            "title": j.get("text") or "",
            "location": (j.get("categories") or {}).get("location"),
            "url": j.get("hostedUrl"),
            "date": datetime.fromtimestamp(created / 1000, tz=timezone.utc).strftime("%Y-%m-%d") if created else None,
            "description": desc[:6000],
            "salary": salary or _extract_salary(desc),
        })
    return postings


def _ashby_location(j: dict):
    """Ashby primary location + secondaryLocations, with the structured
    addressCountry appended when the free-text name alone is not
    classifiable (location_class 'unknown'). 2026-09-28:
    ~200 stored Ashby postings read 'Remote' / a bare city (location class
    'unknown', which never counts as US), while the same job's
    address.postalAddress.addressCountry said 'United States'; and a
    'London' primary with a 'New York City' secondary read non-US."""
    def one(loc, addr):
        loc = str(loc or "").strip()
        country = str((((addr or {}) if isinstance(addr, dict) else {})
                       .get("postalAddress") or {}).get("addressCountry") or "").strip()
        if country and country.lower() not in loc.lower() \
                and location_class(loc) == "unknown":
            loc = f"{loc} ({country})" if loc else country
        return loc
    parts = [one(j.get("location"), j.get("address"))]
    for sec in j.get("secondaryLocations") or []:
        if isinstance(sec, dict):
            parts.append(one(sec.get("location"), sec.get("address")))
    parts = [p for i, p in enumerate(parts) if p and p not in parts[:i]]
    return "; ".join(parts) or None


async def fetch_ashby(session, slug: str):
    data = await _fetch(
        session, f"https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=true")
    if data is None:
        return None
    postings = []
    for j in data.get("jobs", []):
        desc = _clean_html(j.get("descriptionHtml") or j.get("descriptionPlain"))
        comp = j.get("compensation") or {}
        salary = (comp.get("compensationTierSummary")
                  or comp.get("scrapeableCompensationSalarySummary")
                  or _extract_salary(desc))
        postings.append({
            "native_id": f"ab:{slug}:{j.get('id')}",
            "title": j.get("title") or "",
            "location": _ashby_location(j),
            "url": j.get("jobUrl") or j.get("applyUrl"),
            "date": (j.get("publishedAt") or "")[:10] or None,
            "description": desc[:6000],
            "salary": salary,
        })
    return postings


async def fetch_smartrecruiters(session, slug: str):
    """SmartRecruiters public postings API. The list endpoint has no
    descriptions; details are fetched one level deeper for title-relevant
    postings only (capped) to keep probe cost sane."""
    data = await _fetch(session,
                        f"https://api.smartrecruiters.com/v1/companies/{slug}/postings?limit=100")
    if not isinstance(data, dict):
        return None
    content = data.get("content") or []
    if not content:
        return None
    title_terms = [t.lower() for t in DEFAULT_TITLE_TERMS]
    postings, details_fetched = [], 0
    for j in content[:100]:
        title = j.get("name") or ""
        desc = ""
        if details_fetched < _DETAIL_CAP and any(t in title.lower() for t in title_terms):
            details_fetched += 1
            try:
                det = await _fetch(
                    session,
                    f"https://api.smartrecruiters.com/v1/companies/{slug}/postings/{j.get('id')}")
                sections = ((det or {}).get("jobAd") or {}).get("sections") or {}
                desc = " ".join(
                    _clean_html((sections.get(k) or {}).get("text"))
                    for k in ("jobDescription", "qualifications", "additionalInformation"))
            except Exception:
                desc = ""
        loc = j.get("location") or {}
        postings.append({
            "native_id": f"sr:{slug}:{j.get('id')}",
            "title": title,
            "location": ", ".join(filter(None, [loc.get("city"), loc.get("country")])) or None,
            "url": f"https://jobs.smartrecruiters.com/{slug}/{j.get('id')}",
            "date": (j.get("releasedDate") or "")[:10] or None,
            "description": desc[:6000],
            "salary": _extract_salary(desc),
        })
    return postings


async def fetch_workable(session, slug: str):
    """Workable public widget API (details=true carries descriptions)."""
    data = await _fetch(
        session, f"https://apply.workable.com/api/v1/widget/accounts/{slug}?details=true")
    if not isinstance(data, dict):
        return None
    jobs = data.get("jobs") or []
    if not jobs:
        return None
    postings = []
    for j in jobs[:100]:
        desc = _clean_html(j.get("description"))
        postings.append({
            "native_id": f"wk:{slug}:{j.get('shortcode') or j.get('id')}",
            "title": j.get("title") or "",
            "location": ", ".join(filter(None, [j.get("city"), j.get("country")])) or None,
            "url": j.get("url") or j.get("shortlink"),
            "date": (j.get("published_on") or j.get("created_at") or "")[:10] or None,
            "description": desc[:6000],
            "salary": _extract_salary(desc),
        })
    return postings


async def fetch_recruitee(session, slug: str):
    """Recruitee public careers API ({slug}.recruitee.com/api/offers/)."""
    data = await _fetch(session, f"https://{slug}.recruitee.com/api/offers/")
    if not isinstance(data, dict):
        return None
    offers = data.get("offers") or []
    if not offers:
        return None
    postings = []
    for j in offers[:100]:
        desc = _clean_html(
            (j.get("description") or "") + " " + (j.get("requirements") or ""))
        postings.append({
            "native_id": f"rc:{slug}:{j.get('id')}",
            "title": j.get("title") or "",
            "location": j.get("location") or j.get("city"),
            "url": j.get("careers_url") or j.get("careers_apply_url"),
            "date": (j.get("published_at") or j.get("created_at") or "")[:10] or None,
            "description": desc[:6000],
            "salary": _extract_salary(desc),
        })
    return postings


async def _wd_post(session, url: str, payload: dict):
    async with _PROBE_SEMAPHORE:
        await asyncio.sleep(0.3)
        async with session.post(url, json=payload, headers=_HEADERS,
                                **_req_kwargs()) as resp:
            if resp.status == 404:
                return None
            resp.raise_for_status()
            return await resp.json(content_type=None)


_WD_RELATIVE_RE = re.compile(r"Posted\s+(\d+)\+?\s+Days?\s+Ago", re.I)

# Workday boards carry thousands of postings (Novartis alone ~4k), so instead
# of paging the whole board we run its native full-text search with the
# candidate-relevant vocabulary and union the results.
_WD_SEARCHES = ["statistician", "biostatistics", "machine learning",
                "data scientist", "quantitative"]


def _wd_posted_to_iso(posted: str):
    """'Posted 7 Days Ago' -> ISO date (approx; '30+' floors at 30)."""
    p = (posted or "").strip().lower()
    if p == "posted today":
        days = 0
    elif p == "posted yesterday":
        days = 1
    else:
        m = _WD_RELATIVE_RE.search(posted or "")
        if not m:
            return None
        days = int(m.group(1))
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")


async def fetch_workday(session, slug: str):
    """Workday CXS JSON API (validated live 2026-07-02). slug is
    'tenant:wdhost:site'; descriptions come from a per-job detail call,
    fetched for title-relevant postings only (capped)."""
    try:
        tenant, host, site = slug.split(":")
    except ValueError:
        return None
    base = f"https://{tenant}.{host}.myworkdayjobs.com/wday/cxs/{tenant}/{site}"
    title_terms = [t.lower() for t in DEFAULT_TITLE_TERMS]
    seen_paths = {}
    for search in _WD_SEARCHES:
        offset = 0
        while offset < 60:
            data = await _wd_post(session, f"{base}/jobs",
                                  {"appliedFacets": {}, "limit": 20,
                                   "offset": offset, "searchText": search})
            if data is None:
                return None if not seen_paths else list(seen_paths.values())
            jobs = data.get("jobPostings") or []
            for j in jobs:
                path = j.get("externalPath")
                if path and path not in seen_paths:
                    seen_paths[path] = j
            offset += 20
            if offset >= int(data.get("total") or 0) or not jobs:
                break
    postings, details_fetched = [], 0
    for path, j in seen_paths.items():
        title = j.get("title") or ""
        desc, date, url = "", _wd_posted_to_iso(j.get("postedOn")), None
        if details_fetched < _DETAIL_CAP and any(t in title.lower() for t in title_terms):
            details_fetched += 1
            try:
                det = await _fetch(session, f"{base}{path}")
                info = (det or {}).get("jobPostingInfo") or {}
                desc = _clean_html(info.get("jobDescription"))
                date = (info.get("startDate") or "")[:10] or date
                url = info.get("externalUrl")
            except Exception:
                pass
        postings.append({
            "native_id": f"wd:{tenant}:{path}",
            "title": title,
            "location": j.get("locationsText"),
            "url": url or f"https://{tenant}.{host}.myworkdayjobs.com/{site}{path}",
            "date": date,
            "description": desc[:6000],
            "salary": _extract_salary(desc),
        })
    return postings


# Every fetch_* posting dict must carry these; enforced at the consumption site.
_REQUIRED_POSTING_KEYS = {"native_id", "title", "location", "url",
                          "date", "description", "salary"}

_FETCHERS = {"greenhouse": fetch_greenhouse, "lever": fetch_lever,
             "ashby": fetch_ashby, "smartrecruiters": fetch_smartrecruiters,
             "workable": fetch_workable, "recruitee": fetch_recruitee,
             "workday": fetch_workday}

# Providers whose board ids a slugified org name can actually hit. Workday
# needs a tenant:host:site triple no slug heuristic can produce - probing it
# would burn a request per org for a guaranteed miss.
_PROBEABLE = {p: f for p, f in _FETCHERS.items() if p != "workday"}


def _board_org_name(provider: str, slug: str) -> str:
    """Org display name for a board slug ('novartis:wd3:...' -> 'novartis')."""
    return slug.split(":")[0] if provider == "workday" else slug


# Evergreen/pipeline requisitions: resume-harvesting funnels, not real roles.
# ~30% of postings are ghost-ish (2026 deep-research briefing); these titles
# are the unambiguous tell.
_EVERGREEN_TITLE_RE = re.compile(
    r"talent (community|network|pool|pipeline)|general (application|interest)|"
    r"future (opportunit|opening)|evergreen|prospective", re.I)


def _ghost_flags(posting: dict) -> list:
    """Ghost-job heuristics computable at ingest (2026 research-validated):
    wide salary band (spread >50% = market-testing/evergreen), evergreen
    title, unmaintained posting (last content update >45d ago). Flags are
    ADVISORY - stored in extra, rendered for the human, and available to the
    repost-forensics scoring pass; nothing is silently dropped."""
    flags = []
    vals = salary_values(posting.get("salary"))[:2]
    if len(vals) == 2 and vals[0] > 0 and (vals[1] - vals[0]) / vals[0] > 0.50:
        flags.append("wide_salary_band")
    if _EVERGREEN_TITLE_RE.search(posting.get("title") or ""):
        flags.append("evergreen_title")
    upd = posting.get("updated_at")
    if upd:
        try:
            age = (datetime.now(timezone.utc)
                   - datetime.strptime(upd, "%Y-%m-%d").replace(tzinfo=timezone.utc)).days
            if age > 45:
                flags.append("unmaintained_45d")
        except ValueError:
            pass
    # PERM labor-market-test ads (visa sponsorship compliance) are pre-filled
    # by the sponsored worker - near-zero external hire probability. "or
    # foreign equivalent" is the boilerplate tell (20 CFR 656.17 ads must
    # state objective degree requirements this way).
    if re.search(r"or\s+foreign\s+(degree\s+)?equivalent",
                 posting.get("description") or "", re.I):
        flags.append("perm_language")
    return flags


# Clearance-SPONSORSHIP tell: "ability to obtain" (vs "active clearance
# required") means the employer will sponsor a first clearance - for a US
# citizen this is the least-competitive high-pay lane there is (2026
# research: cleared MS-level ML runs $120k-$200k with a fraction of the
# applicants; Tier 3 processes in ~138-156 days under TW 2.0).
_CLEARANCE_SPONSOR_RE = re.compile(
    r"\b(ability|able|eligible|eligibility|willing|willingness)\s+to\s+obtain"
    r"\b.{0,80}?(security\s+clearance|clearance)", re.I)


# =========================================================================
# CAP ORDERING - which title-relevant postings survive ats_max_per_board
# =========================================================================
# 2026-09-28 audit: the cap kept the first 40 postings in provider API order,
# and Greenhouse lists alphabetically - at Anthropic only titles A-C survived
# ("Account Executive" .. "AV Engineer") while every "Performance Engineer"
# and "Research Engineer" was cut; 54% of relevant postings were dropped
# nightly, mostly at the best-fit employers. Postings are now ranked by a
# lane-priority penalty (target role first, early-career boost, US first,
# senior/intern/recruiter/sales/wet-lab/5+yr demoted) and then by publish
# date (newest first) BEFORE the cap. Nothing here excludes a posting - the
# ranking only decides what is stored when a board exceeds the cap; the
# precision filters live downstream (js_graph).

# Liam's target roles (2026-09-28): FDE, applied AI/ML, research engineer,
# ML infra / inference / GPU performance, LLM eval / agents, ML-focused data
# scientist, AI solutions engineer. CORE hits rank above BROAD AI/ML hits
# (OpenAI alone has >150 US titles that merely contain 'AI'/'ML').
_TARGET_ROLE_RE = re.compile(
    r"forward[- ]deployed|\bfde\b|deployment strategist|applied (?:ai|ml|machine learning|research)|"
    r"research engineer|machine learning engineer|\bml engineer|\bai engineer|\bmle\b|"
    r"inference|\bgpu\b|\bcuda\b|kernel|performance engineer|"
    r"\bml ?(?:infra|platform|systems|ops)|ai infra|"
    r"model (?:serving|training|evaluation|behavior|performance)|serving|"
    r"\bevals?\b|evaluation|\bagents?\b|agentic|data scientist|"
    r"solutions? (?:engineer|architect)|post-?training|pre-?training|"
    r"applied scientist|deployment engineer|error[- ]correct|\bqec\b|decod(?:er|ing)|"
    r"computational (?:biolog|scien|chem)|protein (?:design|engineer|ml|language)",
    re.I)
_BROAD_AI_RE = re.compile(
    r"infrastructure|\bllms?\b|research scientist|member of technical staff|"
    r"machine learning|\bml\b|\bai\b|\bai/ml\b", re.I)
_EARLY_RE = re.compile(
    r"new[- ]grad|early[- ]career|entry[- ]level|junior|\bjr\b|university (?:grad|hire)|"
    r"recent grad|emerging talent|\b20(?:26|27)\b|\b(?:engineer|scientist|developer)\s*(?:i|1)\b"
    r"|\bassociate\b", re.I)
_MTS_RE = re.compile(r"(?:member of (?:the )?)?technical staff", re.I)
_SENIOR_RE = re.compile(
    r"\b(?:senior|sr|staff|principal|lead|leader|manager|director|head|vp|"
    r"vice president|chief|distinguished|iii|iv)\b", re.I)
_INTERN_RE = re.compile(r"\b(?:intern|internship|co-?op|apprentice(?:ship)?)\b", re.I)
_JUNK_ROLE_RE = re.compile(
    r"recruit|talent (?:partner|acquisition|sourc)|sourcer|account (?:executive|manager|director)|"
    r"\bsales\b(?! engineer)|business development|\b[bs]dr\b|partnerships? manager|"
    r"\bpayroll\b|\blegal counsel\b|paralegal", re.I)
_WETLAB_RE = re.compile(
    r"wet[- ]lab|\bbench\b|laborator|technician|cell culture|\bassay|in vivo|vivarium|"
    r"histolog|\bchemist\b|process scientist|manufacturing|biolog(?:y|ist)|\bclinical\b", re.I)
_COMPUTATIONAL_RE = re.compile(r"comput|machine|\bml\b|\bai\b|data|software|informatic", re.I)
_PROGRAM_RE = re.compile(r"\bfellow(?:ship)?\b|\bresiden(?:t|cy)\b", re.I)
_YOE_RE = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:(?:-|–|to)\s*\d{1,2}\s*\+?\s*)?years?'?(?:\s+of)?"
    r"(?:\s+[\w/,-]+){0,5}?\s+experience", re.I)

_US_STATES = (
    "alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|florida|"
    "hawaii|idaho|illinois|indiana|iowa|kansas|kentucky|louisiana|maine|maryland|"
    "massachusetts|michigan|minnesota|mississippi|missouri|montana|nebraska|nevada|"
    "new hampshire|new jersey|new mexico|new york|north carolina|north dakota|ohio|"
    "oklahoma|oregon|pennsylvania|rhode island|south carolina|south dakota|tennessee|"
    "texas|utah|vermont|virginia|washington|west virginia|wisconsin|wyoming|"
    "georgia|district of columbia")
_US_CITIES = (
    "san francisco|bay area|silicon valley|new york|nyc|seattle|boston|austin|palo alto|"
    "mountain view|menlo park|sunnyvale|san jose|san mateo|redwood city|santa clara|"
    "south san francisco|oakland|berkeley|emeryville|los angeles|santa monica|san diego|"
    r"irvine|chicago|denver|boulder|atlanta|pittsburgh|philadelphia|washington,? d\.?c|"
    "arlington|reston|mclean|bethesda|baltimore|raleigh|durham|research triangle|"
    "miami|dallas|houston|salt lake|phoenix|portland|minneapolis|detroit|ann arbor|"
    r"madison|columbus|nashville|st\.? louis|kansas city|princeton|new haven|"
    "somerville|kendall square|redmond|kirkland|bellevue|los alamos|livermore|"
    "oak ridge|lemont|upton|albuquerque|huntsville|brooklyn|manhattan|jersey city|"
    "hoboken|stamford|greenwich|cupertino|foster city|burlingame|san carlos|"
    "athens, ga|tysons|waltham|pasadena|fremont|culver city|el segundo|plano|tampa|"
    "orlando|charlotte|cleveland|cincinnati|indianapolis|milwaukee|omaha|herndon|"
    "chantilly|la ?jolla|socal|norcal|carlsbad|tarrytown|armonk|san fransisco|"
    "sleepy hollow|east hanover|fort worth|lehi|evanston|chapel hill|rockville")
# 'U.S.' is matched outside the \b..\b group: a trailing \b after the final
# '.' never matches before a space ('U.S. Remote' used to read 'unknown').
_US_RE = re.compile(
    rf"\b(?:united states|usa|{_US_STATES}|{_US_CITIES})\b|\bu\.s\.(?:a\.?)?(?!\w)|\bsf\b|"
    r"\bny\b|\bus\b(?:[- ]remote)?|remote[- ,(]*us\b|\bu\.?s\.?-based", re.I)
# Town names shared by a US city and a non-US city: neutralized before the
# non-US check when followed by a US state code ('Dublin, CA', 'Vienna, VA',
# 'Paris, TX'). Deliberately excludes Delhi/Berlin/Cordoba (', IN' / ', DE' /
# ', AR' are also India/Germany/Argentina country codes).
_AMBIG_US_TOWN_RE = re.compile(
    r"\b(?:dublin|vienna|paris|athens|london|manchester|birmingham|milan|valencia|"
    r"cambridge|oxford|bristol)(?=\s*,\s*(?:CA|OH|VA|TX|GA|KY|NH|AL|MI|MA|CT|PA|NY|TN)\b)",
    re.I)
_US_CODE_RE = re.compile(
    r"(?:,|(?i:remote)\s*[-–(])\s*(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|"
    r"MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)\b")
_NON_US_RE = re.compile(
    r"\b(?:canada|toronto|vancouver|montr[eé]al|ottawa|waterloo|calgary|ontario|quebec|"
    r"british columbia|united kingdom|\buk\b|england|scotland|london|edinburgh|"
    r"oxford|cambridge,? uk|bristol|ireland|dublin|limerick|cork|germany|berlin|munich|"
    r"m[uü]nchen|hamburg|frankfurt|france|paris|nice|lyon|switzerland|z[uü]rich|basel|"
    r"geneva|lausanne|netherlands|amsterdam|rotterdam|belgium|brussels|spain|madrid|"
    r"barcelona|portugal|lisbon|italy|milan|austria|vienna|poland|warsaw|krak[oó]w|"
    r"czech|prague|sweden|stockholm|denmark|copenhagen|norway|oslo|finland|helsinki|"
    r"estonia|tallinn|israel|tel aviv|india|bangalore|bengaluru|hyderabad|pune|mumbai|"
    r"chennai|gurgaon|gurugram|noida|delhi|gift city|singapore|japan|tokyo|korea|seoul|"
    r"china|beijing|shanghai|shenzhen|hong kong|taiwan|taipei|australia|sydney|"
    r"melbourne|new zealand|auckland|brazil|brasil|s[aã]o paulo|florian[oó]polis|remoto|"
    r"mexico|m[eé]xico|argentina|buenos aires|colombia|bogot[aá]|chile|santiago|"
    r"uae|dubai|abu dhabi|saudi|riyadh|qatar|doha|egypt|nigeria|lagos|kenya|nairobi|"
    r"south africa|philippines|manila|vietnam|indonesia|malaysia|thailand|"
    r"emea|apac|latam|europe|european union|eu)\b", re.I)
_NEW_MEXICO_RE = re.compile(r"new m[eé]xico", re.I)
_LOC_SPLIT_RE = re.compile(r"\s*(?:;|\||/|\n|&|\+|\bor\b|\band\b|•)\s*", re.I)


def location_class(location) -> str:
    """'us' | 'non_us' | 'unknown' for an ATS location string. Multi-location
    postings ('London; New York, NY') count as US when ANY segment is US.
    Bare 'Remote' / 'Hybrid' / 'North America' / empty -> 'unknown' (never
    defaults to US - Liam's rule)."""
    loc = str(location or "").strip()
    if not loc:
        return "unknown"
    saw_non_us = False
    for seg in _LOC_SPLIT_RE.split(loc):
        if not seg:
            continue
        seg_us, seg_non_us = _seg_class(seg)
        if seg_us and not seg_non_us:
            return "us"
        if seg_us and seg_non_us and "," in seg:
            # Comma-joined city lists ('Chicago, New York, Amsterdam',
            # 'London, New York'): US when any comma piece is a US place on
            # its own. State codes are not trusted without their city here
            # (_US_CODE_RE needs the comma), so 'Toronto, ON, CA' stays non-US.
            if any(_seg_class(piece) == (True, False) for piece in seg.split(",")):
                return "us"
        saw_non_us = saw_non_us or seg_non_us
    return "non_us" if saw_non_us else "unknown"


def _seg_class(seg: str) -> tuple:
    """(names a US place, names a non-US place) for one location segment."""
    scrub = _AMBIG_US_TOWN_RE.sub(" ", _NEW_MEXICO_RE.sub(" ", seg))
    return (bool(_US_RE.search(seg) or _US_CODE_RE.search(seg)),
            bool(_NON_US_RE.search(scrub)))


def min_years_required(text) -> int | None:
    """Smallest 'N+ years ... experience' figure in a posting, or None."""
    vals = [int(m.group(1)) for m in _YOE_RE.finditer(str(text or "")[:8000])]
    vals = [v for v in vals if 0 < v <= 20]
    return min(vals) if vals else None


def _date_ordinal(date) -> int:
    try:
        return datetime.strptime(str(date)[:10], "%Y-%m-%d").toordinal()
    except (TypeError, ValueError):
        return 0


def cap_penalty(p: dict) -> int:
    """Lane-priority penalty (lower = stored first). See module comment."""
    title = p.get("title") or ""
    t_no_mts = _MTS_RE.sub(" ", title)
    early = bool(_EARLY_RE.search(t_no_mts))
    if _TARGET_ROLE_RE.search(title):
        pen = 0 if early else 1
    elif _BROAD_AI_RE.search(title):
        pen = 1 if early else 2
    else:
        pen = 2 if early else 3
    pen += {"us": 0, "unknown": 1, "non_us": 4}[location_class(p.get("location"))]
    if _SENIOR_RE.search(t_no_mts):
        pen += 3
    if _INTERN_RE.search(title):
        pen += 3
    if _JUNK_ROLE_RE.search(title):
        pen += 5
    if _WETLAB_RE.search(title) and not _COMPUTATIONAL_RE.search(title):
        pen += 2
    if _PROGRAM_RE.search(title):
        pen += 1        # fellowships/residencies -> weekly digest, not daily slots
    yrs = min_years_required(p.get("description"))
    if yrs is not None:
        pen += 3 if yrs >= 5 else (1 if yrs >= 3 else 0)
    return pen


def rank_for_cap(postings: list, title_terms: list) -> list:
    """Title-passing postings ordered for the per-board cap: lane-priority
    penalty ascending, then publish date newest first, then API order."""
    rel = [(i, p) for i, p in enumerate(postings)
           if any(t in (p.get("title") or "").lower() for t in title_terms)]
    rel.sort(key=lambda ip: (cap_penalty(ip[1]), -_date_ordinal(ip[1].get("date")), ip[0]))
    return [p for _, p in rel]


# =========================================================================
# CURATED TARGET BOARDS (shared/target_boards.json -> target_boards.json)
# =========================================================================

def target_boards_path(cfg: dict) -> str:
    """Env JOB_SWARM_TARGET_BOARDS > config ats_target_boards_path >
    target_boards.json next to this file (the deploy copies it there)."""
    p = (os.environ.get("JOB_SWARM_TARGET_BOARDS")
         or cfg.get("ats_target_boards_path")
         or os.path.join(os.path.dirname(os.path.abspath(__file__)), "target_boards.json"))
    return os.path.expanduser(p)


def load_target_boards(cfg: dict):
    """Parsed curated board file, or None (missing/invalid -> legacy behavior;
    previously applied 'dropped' rows stay dropped in the DB either way)."""
    path = target_boards_path(cfg)
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"[ATS] target boards file not found ({path}) - curated seeds/drops skipped")
        return None
    except (OSError, ValueError) as e:
        print(f"[ATS] target boards file unreadable ({path}): {e}")
        return None
    if not isinstance(data, dict) or not isinstance(data.get("boards"), list):
        print(f"[ATS] target boards file malformed ({path}) - ignored")
        return None
    data.setdefault("drop", [])
    return data


def _extra_drops(cfg: dict) -> list:
    """config ats_extra_drop: ['provider:slug', ...] (slug may contain ':' for
    Workday) - drops the curated file missed (e.g. Takeda Workday)."""
    out = []
    for item in cfg.get("ats_extra_drop", []) or []:
        provider, _, slug = str(item).partition(":")
        if provider and slug:
            out.append({"org_key": swarm_db.org_key_from_name(_board_org_name(provider, slug)),
                        "provider": provider, "slug": slug, "reason": "config ats_extra_drop"})
    return out


def apply_target_boards(conn, tb, extra_drop=()) -> tuple:
    """Registers curated boards as resolved seeds and marks drop[] boards
    'dropped'. Drops are applied FIRST so a keep entry that shares an
    (org_key, provider) with a dropped slug-collision wins. A keep board
    whose current row is 'dead' under the SAME slug stays dead (evidence
    beats curation; the dead-board re-probe path handles provider moves).
    Returns (drop_set, board_meta, n_registered, n_dropped)."""
    drops = list((tb or {}).get("drop", [])) + list(extra_drop)
    keeps = list((tb or {}).get("boards", []))
    keep_set = {(b.get("provider"), b.get("slug")) for b in keeps}
    drop_set, n_dropped = set(), 0
    for d in drops:
        prov, slug = d.get("provider"), d.get("slug")
        if not prov or not slug or (prov, slug) in keep_set:
            continue
        drop_set.add((prov, slug))
        n_dropped += swarm_db.drop_board(
            conn, d.get("org_key") or swarm_db.org_key_from_name(slug), prov, slug)
    board_meta, n_reg = {}, 0
    for b in keeps:
        prov, slug, org_key = b.get("provider"), b.get("slug"), b.get("org_key")
        if prov not in _FETCHERS or not slug or not org_key:
            continue
        board_meta[(prov, slug)] = {k: b[k] for k in ("lane", "tier") if b.get(k) is not None}
        swarm_db.ensure_org(conn, org_key, b.get("org") or org_key, "target_board")
        cur = swarm_db.ats_resolution(conn, org_key).get(prov)
        if cur is None or cur[0] != slug or cur[1] not in ("resolved", "dead"):
            swarm_db.store_ats_resolution(conn, org_key, prov, slug, "resolved", force=True)
            n_reg += 1
    conn.commit()
    return drop_set, board_meta, n_reg, n_dropped


# =========================================================================
# BOARD DISCOVERY - probe corpus orgs, cache outcomes
# =========================================================================

# Providers a slug guess can hit that are worth probing. 2026-09-28 curation
# dropped every smartrecruiters/workable/recruitee board (46 of 46 off-lane or
# non-US), so probing them spends 3 requests per org for noise. Config:
# ats_probe_providers.
DEFAULT_PROBE_PROVIDERS = ["greenhouse", "ashby", "lever"]

# Org sources that essentially never yield a board worth polling (lifetime,
# 2026-09-28 live DB: orgs probed -> boards resolved): sos_co 3440->7,
# sos_ny 1055->2, formd 1071->5, arxiv 22->2, nih 245->6, usaspending 3->0,
# usajobs 147->0, warn 79->6, clinicaltrials 699->22, ct_event 533->23,
# tenk 59->21 - and 0 of the 50 boards found ONLY via these sources survived
# the curated target_boards.json keep list. Last 7 days, 67% of probes went
# to sos_co LLC filings. Orgs with any OTHER source (yc, hn_hiring,
# sponsor_seed, remoteok, ...) are still probed. Config: ats_probe_skip_sources.
DEFAULT_PROBE_SKIP_SOURCES = ["sos_co", "sos_ny", "nih", "arxiv", "formd",
                              "clinicaltrials", "ct_event", "warn", "usaspending",
                              "tenk", "usajobs"]
_HIRING_SOURCES = {"yc", "hn_hiring", "sponsor_seed", "remoteok", "target_board", "ats_seed"}


def _is_transient(e: BaseException, provider: str = "recruitee") -> bool:
    """True for failures that say nothing about whether the board exists
    (timeouts, 429/5xx, resets). 4xx and unparseable bodies are real misses.
    A DNS failure is a real miss ONLY where the slug is part of the hostname
    (recruitee: <slug>.recruitee.com); for greenhouse/ashby/lever the host is
    fixed, so a DNS failure is a resolver/network outage and must not be
    cached as a 90-day miss."""
    if isinstance(e, aiohttp.ClientResponseError):
        return e.status == 429 or e.status >= 500
    slug_in_host = provider == "recruitee"
    dns_err = getattr(aiohttp, "ClientConnectorDNSError", None)
    if dns_err is not None and isinstance(e, dns_err):
        return not slug_in_host
    if isinstance(e, aiohttp.ClientConnectorError) and \
            isinstance(getattr(e, "os_error", None), socket.gaierror):
        return not slug_in_host
    return isinstance(e, (asyncio.TimeoutError, aiohttp.ClientError, ConnectionError, OSError))


async def _probe_org(session, org: dict, conn, providers=None,
                     max_candidates: int = 3, timeout_s: float = 20.0) -> list:
    """Tries each candidate slug on each provider for one org; returns the
    boards resolved. Per provider: the first candidate that returns postings
    wins ('resolved' with that slug). If every candidate cleanly missed the
    row is 'miss' and its slug field records every candidate tried
    ('retellai|retell-ai') so the v2 backlog knows what was covered. If any
    candidate hit a transient error the row is 'error' (retried next night)
    instead of a 90-day 'miss'. 'resolved'/'dropped' rows are never touched."""
    if providers is None:
        providers = DEFAULT_PROBE_PROVIDERS
    providers = [p for p in providers if p in _PROBEABLE]
    cands = _slug_candidates(org, max_candidates)
    existing = swarm_db.ats_resolution(conn, org["org_key"])
    resolved = []
    token = _REQ_TIMEOUT.set(timeout_s)
    try:
        for provider in providers:
            if existing.get(provider, (None, None))[1] in ("resolved", "dropped"):
                continue
            if not cands:
                swarm_db.store_ats_resolution(conn, org["org_key"], provider,
                                              _slugify(org.get("display_name")), "miss")
                conn.commit()
                continue
            hit, errored = None, False
            for slug in cands:
                try:
                    postings = await _PROBEABLE[provider](session, slug)
                except Exception as e:
                    if _is_transient(e, provider):
                        errored = True
                        continue
                    postings = None
                if postings:
                    hit = slug
                    break
            if hit:
                status, slug_field = "resolved", hit
                resolved.append({"org_key": org["org_key"], "provider": provider, "slug": hit})
            else:
                status, slug_field = ("error" if errored else "miss"), "|".join(cands)
            swarm_db.store_ats_resolution(conn, org["org_key"], provider, slug_field, status)
            # Commit per write: engines run concurrently on ONE SQLite file, and a
            # write transaction held open across the next provider's network fetch
            # starves every other engine's writes ("database is locked" killed the
            # whole arXiv source on the 2026-07-02 nightly).
            conn.commit()
    finally:
        _REQ_TIMEOUT.reset(token)
    return resolved


def slug_v2_backlog(conn, limit: int, skip_sources, max_candidates: int = 3) -> list:
    """All-miss orgs for which the candidate generator now produces a slug
    that was never tried (the pre-2026-09-28 prober tried one bare slugify of
    the legal name). Hiring-source orgs (YC, HN, sponsors, RemoteOK) first."""
    out = []
    for o in swarm_db.all_miss_orgs(conn, skip_sources):
        tried = {t for s in o.get("tried", []) for t in str(s).split("|")}
        if any(c not in tried for c in _slug_candidates(o, max_candidates)):
            out.append(o)
    def _is_hiring(o):
        try:
            return bool(set(json.loads(o.get("sources") or "[]")) & _HIRING_SOURCES)
        except (ValueError, TypeError):
            return False
    out.sort(key=lambda o: 0 if _is_hiring(o) else 1)
    return out[:limit]


# Drop reasons that say "this BOARD/slug is wrong", not "this ORG is off-lane".
# Such orgs stay probe-eligible (their dropped row is never re-probed) - e.g.
# Mistral (lever:mistral dead), Essential AI (greenhouse:essential = Essential
# Anesthesia), Patronus AI, Nomic AI, Adaptive ML: on-lane AI orgs whose real
# board the slug-v2 candidates can still find.
_BOARD_ONLY_DROP_RE = re.compile(r"^\s*(?:dead|slug collision|ambiguous|duplicate)", re.I)


def probe_blocked_orgs(tb, cfg: dict) -> frozenset:
    """Org keys never slug-probed: curated drops whose reason is about the
    org (off-lane, trading desk, big pharma, non-US, gig marketplace...) plus
    config ats_probe_block_orgs. Orgs with a curated keep board are never
    blocked."""
    keep_keys = {b.get("org_key") for b in (tb or {}).get("boards", [])}
    lane_drops = {d.get("org_key") for d in (tb or {}).get("drop", [])
                  if not _BOARD_ONLY_DROP_RE.match(str(d.get("reason") or ""))}
    return frozenset((lane_drops - keep_keys - {None})
                     | set(cfg.get("ats_probe_block_orgs", []) or []))


async def run_discovery(session, conn, cfg: dict, blocked_orgs=frozenset()) -> list:
    """Nightly probe budget, spent in priority order:
      1. transient-error retries (only the errored providers)
      2. orgs whose polled board went 'dead' (provider moves) - weekly
      3. never-probed orgs (source-filtered)
      4. slug-candidate v2 backlog (all-miss orgs with an untried candidate)
      5. 90-day stale misses (source-filtered)
    blocked_orgs (curated-out org_keys + config ats_probe_block_orgs) are
    never probed - otherwise the dead-board path would go looking for a new
    board for e.g. a dropped trading desk."""
    budget = int(cfg.get("ats_probe_per_night", 120))
    skip = cfg.get("ats_probe_skip_sources", DEFAULT_PROBE_SKIP_SOURCES)
    provs = [p for p in cfg.get("ats_probe_providers", DEFAULT_PROBE_PROVIDERS)
             if p in _PROBEABLE]
    max_c = int(cfg.get("ats_probe_slug_candidates", 3))
    t_out = float(cfg.get("ats_probe_timeout_s", 20))
    phases = [
        ("transient-error retry", lambda n: swarm_db.error_retry_orgs(conn, n, skip_sources=skip)),
        ("dead-board re-probe", lambda n: swarm_db.dead_board_orgs(conn, n, skip_sources=skip)),
        ("never-probed", lambda n: swarm_db.unprobed_orgs(conn, n, skip_sources=skip)),
        ("slug-v2 backlog", lambda n: slug_v2_backlog(conn, n, skip, max_c)),
        ("stale-miss 90d", lambda n: swarm_db.stale_miss_orgs(conn, n, skip_sources=skip)),
    ]
    # Error retries get at most half the budget: a slug whose provider keeps
    # answering 5xx/timeouts would otherwise be retried every night forever
    # (there is no attempt counter) and could starve discovery.
    phase_cap = {"transient-error retry": max(1, budget // 2)}
    done, newly = set(), []
    for name, select in phases:
        if budget <= 0:
            break
        n_max = min(budget, phase_cap.get(name, budget))
        orgs = [o for o in select(n_max + len(blocked_orgs))
                if o["org_key"] not in done and o["org_key"] not in blocked_orgs][:n_max]
        n_hit = 0
        for org in orgs:
            done.add(org["org_key"])
            org_provs = provs
            if org.get("providers") is not None:      # error retry: errored only
                org_provs = [p for p in org["providers"] if p in provs]
                for p in org["providers"]:
                    if p not in provs:                 # provider no longer probed
                        swarm_db.store_ats_resolution(conn, org["org_key"], p,
                                                      _slugify(org["display_name"]), "miss")
                conn.commit()
            hits = await _probe_org(session, org, conn, org_provs, max_c, t_out)
            n_hit += len(hits)
            newly.extend(hits)
        budget -= len(orgs)
        if orgs:
            print(f"[ATS] probe/{name}: {len(orgs)} orgs, {n_hit} boards resolved")
    return newly


# =========================================================================
# TOP-LEVEL ENGINE (called from run_all_ingestion)
# =========================================================================

async def ingest_ats_boards(session: aiohttp.ClientSession, cfg: dict) -> list:
    title_terms = [t.lower() for t in cfg.get("ats_title_terms", DEFAULT_TITLE_TERMS)]
    max_per_board = int(cfg.get("ats_max_per_board", 150))
    fetch_timeout = float(cfg.get("ats_fetch_timeout_s", 180))

    conn = swarm_db.connect()

    # ---- Curated target boards: register keeps, mark drops ----------------
    tb = load_target_boards(cfg)
    drop_set, board_meta, n_reg, n_drop = apply_target_boards(conn, tb, _extra_drops(cfg))
    if tb is not None or n_drop:
        print(f"[ATS] target boards: {len(board_meta)} curated "
              f"({n_reg} newly registered), {len(drop_set)} dropped ({n_drop} rows changed)")

    # ---- Ensure seed boards are registered --------------------------------
    for provider, slugs in SEED_BOARDS.items():
        for slug in slugs:
            if (provider, slug) in drop_set:
                continue      # curated out (trading desks, big-pharma Workday, ...)
            org_name = _board_org_name(provider, slug)
            org_key = swarm_db.org_key_from_name(org_name)
            existing = swarm_db.ats_resolution(conn, org_key)
            if provider not in existing:
                swarm_db.touch_org(conn, org_name, "ats_seed")
                swarm_db.store_ats_resolution(conn, org_key, provider, slug, "resolved")
    conn.commit()

    # ---- Register conference-sponsor orgs as probe candidates -------------
    # NeurIPS/ICML sponsorship = an ML org with discretionary budget. Names
    # from config flow through touch_org into the normal slug-probe rotation,
    # so each costs one probe ever and resolved boards persist.
    for name in cfg.get("sponsor_orgs", []):
        if not conn.execute(
                "SELECT 1 FROM orgs WHERE org_key = ?",
                (swarm_db.org_key_from_name(name),)).fetchone():
            swarm_db.touch_org(conn, name, "sponsor_seed")
    conn.commit()

    # ---- Discovery ----------------------------------------------------------
    blocked = probe_blocked_orgs(tb, cfg)
    newly_resolved = await run_discovery(session, conn, cfg, frozenset(blocked))
    conn.commit()
    print(f"[ATS] discovery: {len(newly_resolved)} new boards resolved"
          + (": " + ", ".join(f"{b['provider']}/{b['slug']}" for b in newly_resolved)
             if newly_resolved else ""))

    # ---- Pull postings from every resolved board ---------------------------
    boards = [b for b in swarm_db.resolved_boards(conn)
              if (b["provider"], b["slug"]) not in drop_set]
    docs = []
    seen_native = set()
    n_total = n_rel = n_capped = n_touched = 0
    token = _REQ_TIMEOUT.set(fetch_timeout)
    try:
        for board in boards:
            fetcher = _FETCHERS.get(board["provider"])
            if fetcher is None:
                continue
            try:
                postings = await fetcher(session, board["slug"]) or []
            except Exception as e:
                # Failed fetch: NOTHING is touched, so no posting is marked live
                # (or dead) on a night we couldn't see the board.
                print(f"[ATS] {board['provider']}/{board['slug']} fetch failed: {e}")
                continue
            # A fetch_* that drops a key must not KeyError the whole engine
            # (2026-07-03: an edit to fetch_greenhouse lost "url" and killed the run).
            for p in postings:
                missing = _REQUIRED_POSTING_KEYS - p.keys()
                if missing:
                    print(f"[ATS] WARNING {board['provider']}/{board['slug']}: "
                          f"posting missing {sorted(missing)} - filled with None")
                    for k in missing:
                        p[k] = None
            postings = [p for p in postings if p["native_id"] and p["title"]]
            # Liveness for EVERY served posting (incl. past the cap / title
            # gate); docs absent from this successful fetch are not touched
            # and age out - that is the closure / ghost signal.
            # One timestamp per board fetch, shared by the touch and by every
            # doc stored from this fetch (doc['seen_at'] -> upsert_doc), so
            # js_graph's per-board liveness compares like with like even
            # though upsert runs hours later in the analyze job.
            seen_at = swarm_db._now()
            n_touched += swarm_db.touch_docs_last_seen(
                conn, [_doc_id(board["provider"], p["native_id"]) for p in postings],
                seen_at=seen_at)
            ranked = rank_for_cap(postings, title_terms)
            swarm_db.record_board_snapshot(conn, board["org_key"], len(postings), len(ranked))
            conn.commit()   # keep write txns ms-scale - next board fetch is network
            n_total += len(postings)
            n_rel += len(ranked)
            meta = board_meta.get((board["provider"], board["slug"]), {})
            kept = 0
            for p in ranked:
                if p["native_id"] in seen_native:
                    continue
                if kept >= max_per_board:
                    n_capped += 1
                    continue
                seen_native.add(p["native_id"])
                kept += 1
                gflags = _ghost_flags(p)
                sponsors_clearance = bool(
                    _CLEARANCE_SPONSOR_RE.search(p.get("description") or ""))
                docs.append({
                    "doc_id": _doc_id(board["provider"], p["native_id"]),
                    "source": "ats_jobs",
                    "seen_at": seen_at,
                    "org": _board_org_name(board["provider"], board["slug"]),
                    "date": p["date"],
                    "title": f"{p['title']} - {p['location'] or 'location n/a'}",
                    "url": p["url"],
                    "text": f"{p['title']}. {p['description']}",
                    "contacts": {"apply_url": p["url"],
                                 "contact_basis": "public job posting on the company's own careers board"},
                    "extra": {"provider": board["provider"], "board": board["slug"],
                              "location": p["location"], "salary": p["salary"],
                              "posting": True,
                              "loc_class": location_class(p["location"]),
                              **meta,
                              **({"updated_at": p["updated_at"]}
                                 if p.get("updated_at") else {}),
                              **({"ghost_flags": gflags} if gflags else {}),
                              **({"clearance_sponsor": True}
                                 if sponsors_clearance else {})},
                })
    finally:
        _REQ_TIMEOUT.reset(token)
    conn.commit()
    # Board health: demote resolved boards that have only ever snapshotted
    # zero jobs (bad seed slug / provider move) so the failure is visible in
    # the log instead of silently wasting a fetch slot forever.
    dead = swarm_db.demote_dead_boards(conn)
    if dead:
        conn.commit()
        print("[ATS] demoted dead boards (all-zero snapshot history): "
              + ", ".join(f"{d['provider']}/{d['slug']}" for d in dead))
    conn.close()
    print(f"[ATS] {len(docs)} postings stored across {len(boards)} boards "
          f"({n_total} served, {n_rel} title-relevant, {n_capped} past the "
          f"{max_per_board}/board cap; last_seen refreshed on {n_touched} existing docs)")
    return docs


# =========================================================================
# REMOTEOK - public JSON feed of remote roles
# =========================================================================

async def ingest_remoteok(session: aiohttp.ClientSession, cfg: dict) -> list:
    title_terms = [t.lower() for t in cfg.get("ats_title_terms", DEFAULT_TITLE_TERMS)]
    try:
        data = await _fetch(session, "https://remoteok.com/api")
    except Exception as e:
        print(f"[RemoteOK] fetch failed: {e}")
        return []
    docs = []
    for j in (data or []):
        if not isinstance(j, dict) or not j.get("position"):
            continue  # first element is a legal notice
        title_low = j["position"].lower()
        if not any(t in title_low for t in title_terms):
            continue
        desc = _clean_html(j.get("description"))
        salary = None
        if j.get("salary_min") and j.get("salary_max"):
            salary = f"${int(j['salary_min']):,} - ${int(j['salary_max']):,}"
        docs.append({
            "doc_id": _doc_id("remoteok", str(j.get("id"))),
            "source": "remoteok",
            "org": j.get("company") or "unknown",
            "date": (j.get("date") or "")[:10] or None,
            "title": f"{j['position']} - REMOTE ({j.get('company')})",
            "url": j.get("url"),
            "text": f"{j['position']}. {desc[:6000]}",
            "contacts": {"apply_url": j.get("apply_url") or j.get("url"),
                         "contact_basis": "public job posting"},
            "extra": {"provider": "remoteok", "location": "Remote",
                      "salary": salary or _extract_salary(desc), "posting": True,
                      "tags": j.get("tags")},
        })
    print(f"[RemoteOK] {len(docs)} relevant remote postings")
    return docs
