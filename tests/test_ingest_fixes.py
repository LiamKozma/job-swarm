"""Tests for the 2026-09-28 ingest fixes (cap ordering, liveness, discovery,
curated target boards). Pure local: SQLite fixture built from the live
schema dump, every HTTP call replaced by an in-process fake.

    python3 -m pytest -q tests/test_ingest_fixes.py
Env JOB_SWARM_SCHEMA can point at a schema.sql dump; otherwise swarm_db's own
CREATE statements build the fixture.
"""

import asyncio
import json
import os
import socket
import sqlite3
import sys

import aiohttp
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import ats_engine  # noqa: E402
import swarm_db    # noqa: E402

_SCHEMA_CANDIDATES = [
    os.environ.get("JOB_SWARM_SCHEMA", ""),
    os.path.join(os.path.dirname(os.path.dirname(HERE)), "schema.sql"),
]


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture
def db(tmp_path, monkeypatch):
    """Fresh SQLite fixture using the REAL live schema when available."""
    path = str(tmp_path / "job_swarm.db")
    schema = next((p for p in _SCHEMA_CANDIDATES if p and os.path.exists(p)), None)
    if schema:
        raw = sqlite3.connect(path)
        raw.executescript(open(schema).read())
        raw.commit()
        raw.close()
    monkeypatch.setattr(swarm_db, "DB_PATH", path)
    conn = swarm_db.connect(path)
    yield conn
    conn.close()


def _org(conn, key, name, sources, website=None, first_seen="2026-07-01 00:00:00"):
    conn.execute(
        "INSERT INTO orgs (org_key, display_name, sources, website, first_seen, last_seen) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (key, name, json.dumps(sources), website, first_seen, first_seen))


def _board(conn, key, provider, slug, status, checked="2026-09-01 00:00:00"):
    conn.execute(
        "INSERT OR REPLACE INTO ats_boards VALUES (?, ?, ?, ?, ?)",
        (key, provider, slug, status, checked))


def _posting(nid, title, loc="San Francisco, CA", date="2026-09-01", desc=""):
    return {"native_id": nid, "title": title, "location": loc, "url": f"https://x/{nid}",
            "date": date, "description": desc, "salary": None}


# =========================================================================
# 1. cap ordering
# =========================================================================

def _anthropic_like_board():
    """Alphabetical (Greenhouse API order) board where the target roles sit
    past position 40, mirroring the live Anthropic board."""
    postings = []
    for i in range(60):
        postings.append(_posting(f"gh:anthropic:{i}", f"Account Executive, AI Platform {i:02d}"))
    for i in range(30):
        postings.append(_posting(f"gh:anthropic:b{i}", f"Brand Designer {i:02d}"))   # not title-relevant
    postings += [
        _posting("gh:anthropic:pe1", "Performance Engineer, GPU", date="2026-08-01"),
        _posting("gh:anthropic:pe2", "Performance Engineer, Inference Systems", date="2026-09-20"),
        _posting("gh:anthropic:re1", "Research Engineer, Post-Training Evals", date="2026-09-10"),
        _posting("gh:anthropic:re2", "Research Engineer, Computer Use", loc="London, UK",
                 date="2026-09-25"),
        _posting("gh:anthropic:st1", "Staff Research Engineer, Pretraining", date="2026-09-26"),
        _posting("gh:anthropic:rc1", "Technical Recruiter, Research", date="2026-09-27"),
        _posting("gh:anthropic:in1", "Research Engineer Intern", date="2026-09-27"),
        _posting("gh:anthropic:fde", "Forward Deployed Engineer, Applied AI (New Grad)",
                 loc="New York, NY", date="2026-09-01"),
    ]
    return postings


def test_target_roles_survive_cap():
    terms = [t.lower() for t in ats_engine.DEFAULT_TITLE_TERMS] + ["sales engineer"]
    ranked = ats_engine.rank_for_cap(_anthropic_like_board(), terms)
    top = [p["title"] for p in ranked[:40]]
    # Old behavior: first 40 in API order = 40 Account Executives.
    for want in ("Performance Engineer, GPU", "Performance Engineer, Inference Systems",
                 "Research Engineer, Post-Training Evals",
                 "Forward Deployed Engineer, Applied AI (New Grad)"):
        assert want in top, want
    assert top[0] == "Forward Deployed Engineer, Applied AI (New Grad)"   # early-career target
    # recency breaks ties inside the same tier: newer PE Inference before older PE GPU
    assert top.index("Performance Engineer, Inference Systems") < top.index("Performance Engineer, GPU")
    # demoted: non-US, staff, intern and recruiter all rank after US target roles
    last_us_target = max(top.index(t) for t in ("Performance Engineer, GPU",
                                                 "Research Engineer, Post-Training Evals"))
    for demoted in ("Research Engineer, Computer Use", "Staff Research Engineer, Pretraining",
                    "Research Engineer Intern", "Technical Recruiter, Research"):
        assert [p["title"] for p in ranked].index(demoted) > last_us_target, demoted
    # non-relevant titles never enter the ranking
    assert not any(p["title"].startswith("Brand Designer") for p in ranked)


def test_yoe_and_program_penalties():
    base = _posting("a", "Machine Learning Engineer")
    five = _posting("b", "Machine Learning Engineer", desc="Requires 5+ years of industry experience.")
    three = _posting("c", "Machine Learning Engineer", desc="3-4 years of relevant experience")
    assert ats_engine.min_years_required(five["description"]) == 5
    assert ats_engine.min_years_required(three["description"]) == 3
    assert ats_engine.cap_penalty(base) < ats_engine.cap_penalty(three) < ats_engine.cap_penalty(five)
    assert ats_engine.cap_penalty(_posting("d", "AI Research Fellow")) > \
        ats_engine.cap_penalty(_posting("e", "AI Research Engineer"))
    # MTS is not 'staff'-senior
    assert ats_engine.cap_penalty(_posting("f", "Member of Technical Staff, Inference")) <= \
        ats_engine.cap_penalty(_posting("g", "Software Engineer, Inference"))


@pytest.mark.parametrize("loc,want", [
    ("San Francisco, CA", "us"), ("New York City", "us"), ("SF", "us"), ("Remote - US", "us"),
    ("Remote (US or Canada)", "us"), ("London; New York, NY", "us"), ("Seattle, WA | Toronto", "us"),
    ("London, UK", "non_us"), ("Gift City, India", "non_us"), ("Florianópolis, Brasil", "non_us"),
    ("Remoto", "non_us"), ("Basel, Switzerland", "non_us"), ("Toronto, ON, CA", "non_us"),
    ("Albuquerque, New Mexico", "us"),
    ("Remote", "unknown"), ("Hybrid", "unknown"), ("", "unknown"), (None, "unknown"),
    ("North America [Remote]", "unknown"),
])
def test_location_class(loc, want):
    assert ats_engine.location_class(loc) == want


# =========================================================================
# 2. slug candidates + transient classification
# =========================================================================

@pytest.mark.parametrize("org,expect_first,also", [
    ({"display_name": "Groq LLC"}, "groq", []),
    ({"display_name": "Retell AI, Inc. (YC W24)"}, "retellai", ["retell-ai"]),
    ({"display_name": "Oscilar.com"}, "oscilar", []),
    ({"display_name": "Perplexity AI Inc", "website": "https://www.perplexity.ai/"},
     "perplexityai", ["perplexity-ai", "perplexity"]),
    ({"display_name": "Baseten Labs, Inc.", "website": "https://baseten.co"},
     "basetenlabs", ["baseten-labs", "baseten"]),
    ({"display_name": "Sim (YC X25)"}, "sim", []),
])
def test_slug_candidates(org, expect_first, also):
    c = ats_engine._slug_candidates(org)
    assert c[0] == expect_first
    for a in also:
        assert a in c
    assert len(c) <= 3 and len(set(c)) == len(c)


def test_slug_candidates_rejects_too_short():
    assert ats_engine._slug_candidates({"display_name": "X."}) == []
    assert ats_engine._slug_candidates({"display_name": ""}) == []


def test_is_transient():
    req = aiohttp.RequestInfo(url=__import__("yarl").URL("https://x"), method="GET",
                              headers={}, real_url=__import__("yarl").URL("https://x"))
    assert ats_engine._is_transient(asyncio.TimeoutError())
    assert ats_engine._is_transient(aiohttp.ClientResponseError(req, (), status=503))
    assert ats_engine._is_transient(aiohttp.ClientResponseError(req, (), status=429))
    assert not ats_engine._is_transient(aiohttp.ClientResponseError(req, (), status=403))
    assert ats_engine._is_transient(aiohttp.ServerDisconnectedError())
    assert not ats_engine._is_transient(ValueError("not json"))
    ck = aiohttp.client_reqrep.ConnectionKey("x.recruitee.com", 443, True, None, None, None, None)
    dns = aiohttp.ClientConnectorError(ck, socket.gaierror(8, "nodename nor servname"))
    assert not ats_engine._is_transient(dns)
    refused = aiohttp.ClientConnectorError(ck, ConnectionRefusedError(61, "refused"))
    assert ats_engine._is_transient(refused)


# =========================================================================
# 3. probing
# =========================================================================

def _fake_fetchers(monkeypatch, table):
    """table: {provider: {slug: postings | Exception}}; unknown slug -> None (404)."""
    calls = []

    def make(provider):
        async def f(session, slug):
            calls.append((provider, slug))
            v = table.get(provider, {}).get(slug)
            if isinstance(v, BaseException):
                raise v
            return v
        return f
    for prov in list(ats_engine._FETCHERS):
        monkeypatch.setitem(ats_engine._FETCHERS, prov, make(prov))
        if prov in ats_engine._PROBEABLE:
            monkeypatch.setitem(ats_engine._PROBEABLE, prov, make(prov))
    return calls


def test_probe_org_candidates_error_and_dropped(db, monkeypatch):
    _org(db, "retellai", "Retell AI, Inc.", ["yc"])
    _board(db, "retellai", "lever", "retellai", "dropped")
    db.commit()
    calls = _fake_fetchers(monkeypatch, {
        "greenhouse": {"retellai": asyncio.TimeoutError()},
        "ashby": {"retell-ai": [_posting("ab:retell-ai:1", "FDE")]},
    })
    org = dict(db.execute("SELECT org_key, display_name, website FROM orgs").fetchone())
    res = run(ats_engine._probe_org(None, org, db, ["greenhouse", "ashby", "lever"]))
    assert res == [{"org_key": "retellai", "provider": "ashby", "slug": "retell-ai"}]
    rows = swarm_db.ats_resolution(db, "retellai")
    assert rows["ashby"] == ("retell-ai", "resolved")
    assert rows["greenhouse"][1] == "error"            # NOT a 90-day miss
    assert rows["lever"] == ("retellai", "dropped")     # dropped never re-probed
    assert ("lever", "retellai") not in calls
    # ashby stopped at the first hit (second candidate)
    assert [c for c in calls if c[0] == "ashby"] == [("ashby", "retellai"), ("ashby", "retell-ai")]


def test_probe_org_clean_miss_records_all_candidates(db, monkeypatch):
    _org(db, "groq", "Groq LLC", ["yc"], website="https://groq.com")
    db.commit()
    _fake_fetchers(monkeypatch, {})
    org = dict(db.execute("SELECT org_key, display_name, website FROM orgs").fetchone())
    run(ats_engine._probe_org(None, org, db, ["greenhouse"]))
    slug, status = swarm_db.ats_resolution(db, "groq")["greenhouse"]
    assert status == "miss" and slug.split("|")[0] == "groq" and "groqllc" in slug.split("|")


def test_selectors_skip_sources_error_dead_v2(db):
    skip = ats_engine.DEFAULT_PROBE_SKIP_SOURCES
    _org(db, "shellllc", "Shell Holdings LLC", ["sos_co"])                  # registry-only
    _org(db, "mixed", "Mixed AI", ["sos_co", "yc"])                          # has a hiring source
    _org(db, "errco", "Err Co Labs", ["hn_hiring"])
    _board(db, "errco", "greenhouse", "errcolabs", "error", "2026-09-01 00:00:00")
    _board(db, "errco", "ashby", "errcolabs", "miss", "2026-09-01 00:00:00")
    _org(db, "benchling", "Benchling", ["ats_seed"])
    _board(db, "benchling", "greenhouse", "benchling", "dead", "2026-09-01 00:00:00")
    _board(db, "benchling", "ashby", "benchling", "miss", "2026-07-01 00:00:00")
    _org(db, "oldmiss", "Retell AI", ["yc"])
    _board(db, "oldmiss", "greenhouse", "retellai", "miss", "2026-09-20 00:00:00")
    _org(db, "v2done", "Modal", ["yc"])
    _board(db, "v2done", "greenhouse", "modal", "miss", "2026-09-20 00:00:00")
    db.commit()
    un = [o["org_key"] for o in swarm_db.unprobed_orgs(db, 10, skip_sources=skip)]
    assert "mixed" in un and "shellllc" not in un
    assert "shellllc" in [o["org_key"] for o in swarm_db.unprobed_orgs(db, 10)]   # legacy behavior
    er = swarm_db.error_retry_orgs(db, 10, skip_sources=skip)
    assert [o["org_key"] for o in er] == ["errco"] and er[0]["providers"] == ["greenhouse"]
    assert [o["org_key"] for o in swarm_db.dead_board_orgs(db, 10, skip_sources=skip)] == ["benchling"]
    v2 = [o["org_key"] for o in ats_engine.slug_v2_backlog(db, 10, skip)]
    assert "oldmiss" in v2          # 'retell-ai' never tried
    assert "v2done" not in v2       # single candidate 'modal' already tried


def test_run_discovery_budget_and_phases(db, monkeypatch):
    _org(db, "errco", "Err Co Labs", ["hn_hiring"])
    _board(db, "errco", "greenhouse", "errcolabs", "error", "2026-09-01 00:00:00")
    _board(db, "errco", "smartrecruiters", "errcolabs", "error", "2026-09-01 00:00:00")
    _org(db, "newco", "NewCo AI", ["yc"])
    _org(db, "regonly", "Regonly Holdings LLC", ["sos_co"])
    db.commit()
    calls = _fake_fetchers(monkeypatch, {"greenhouse": {"errcolabs": [_posting("gh:x:1", "MLE")]}})
    cfg = {"ats_probe_per_night": 5, "ats_probe_providers": ["greenhouse", "ashby", "lever"]}
    newly = run(ats_engine.run_discovery(None, db, cfg))
    assert {"org_key": "errco", "provider": "greenhouse", "slug": "errcolabs"} in newly
    r = swarm_db.ats_resolution(db, "errco")
    assert r["greenhouse"][1] == "resolved"
    assert r["smartrecruiters"][1] == "miss"      # provider no longer probed -> retired
    assert not any(c[1].startswith("regonly") for c in calls)   # registry-only org skipped
    assert swarm_db.ats_resolution(db, "newco")   # never-probed org was probed


# =========================================================================
# 4. drop / target boards / store guard
# =========================================================================

def test_store_guard_and_drop(db):
    _board(db, "imc", "greenhouse", "imc", "resolved")
    db.commit()
    assert swarm_db.drop_board(db, "imc", "greenhouse", "imc") == 1
    assert swarm_db.ats_resolution(db, "imc")["greenhouse"][1] == "dropped"
    assert swarm_db.store_ats_resolution(db, "imc", "greenhouse", "imc", "resolved") is False
    assert swarm_db.ats_resolution(db, "imc")["greenhouse"][1] == "dropped"
    # drop for a board never seen inserts a blocking row
    swarm_db.drop_board(db, "pfizer", "workday", "pfizer:wd1:PfizerCareers")
    assert swarm_db.ats_resolution(db, "pfizer")["workday"][1] == "dropped"
    assert all(b["org_key"] != "imc" for b in swarm_db.resolved_boards(db))


def test_apply_target_boards(db):
    _board(db, "runway", "ashby", "runway", "resolved")              # slug collision
    _board(db, "novartis", "workday", "novartis:wd3:Novartis_Careers", "resolved")
    _board(db, "deadco", "ashby", "deadco", "dead")
    _board(db, "retellai", "ashby", "retellai|retell-ai", "miss")
    db.commit()
    tb = {"boards": [
        {"org": "Runway", "org_key": "runway", "provider": "ashby", "slug": "runway-ml",
         "lane": "applied_ai", "tier": 2},
        {"org": "Hudson River Trading", "org_key": "wehrtyou", "provider": "greenhouse",
         "slug": "wehrtyou", "lane": "quant_ml", "tier": 1},
        {"org": "DeadCo", "org_key": "deadco", "provider": "ashby", "slug": "deadco"},
        {"org": "Retell AI", "org_key": "retellai", "provider": "ashby", "slug": "retell-ai"},
        {"org": "Bogus", "org_key": "bogus", "provider": "myspace", "slug": "bogus"},
    ], "drop": [
        {"org_key": "runway", "provider": "ashby", "slug": "runway"},
        {"org_key": "novartis", "provider": "workday", "slug": "novartis:wd3:Novartis_Careers"},
    ]}
    extra = ats_engine._extra_drops({"ats_extra_drop": ["workday:takeda:wd3:External"]})
    drop_set, meta, n_reg, n_drop = ats_engine.apply_target_boards(db, tb, extra)
    assert ("workday", "takeda:wd3:External") in drop_set
    assert swarm_db.ats_resolution(db, "runway")["ashby"] == ("runway-ml", "resolved")
    assert swarm_db.ats_resolution(db, "novartis")["workday"][1] == "dropped"
    assert swarm_db.ats_resolution(db, "takeda")["workday"][1] == "dropped"
    assert swarm_db.ats_resolution(db, "wehrtyou")["greenhouse"] == ("wehrtyou", "resolved")
    assert db.execute("SELECT display_name FROM orgs WHERE org_key='wehrtyou'").fetchone()[0] \
        == "Hudson River Trading"
    assert swarm_db.ats_resolution(db, "deadco")["ashby"][1] == "dead"       # evidence wins
    assert swarm_db.ats_resolution(db, "retellai")["ashby"] == ("retell-ai", "resolved")
    assert "bogus" not in {b["org_key"] for b in swarm_db.resolved_boards(db)}
    assert meta[("greenhouse", "wehrtyou")] == {"lane": "quant_ml", "tier": 1}
    # idempotent second night
    _, _, n_reg2, n_drop2 = ats_engine.apply_target_boards(db, tb, extra)
    assert n_reg2 == 0 and n_drop2 == 0


# =========================================================================
# 5. liveness + full engine
# =========================================================================

def _doc(conn, provider, nid, seen="2026-08-25 11:11:00"):
    did = ats_engine._doc_id(provider, nid)
    conn.execute(
        "INSERT INTO docs (doc_id, org_key, source, title, text, added_at, last_seen_at) "
        "VALUES (?, 'x', 'ats_jobs', 't', 't', ?, ?)", (did, seen, seen))
    return did


def _last_seen(conn, did):
    return conn.execute("SELECT last_seen_at FROM docs WHERE doc_id = ?", (did,)).fetchone()[0]


def test_touch_docs_last_seen_only_listed(db):
    a = _doc(db, "greenhouse", "gh:a:1")
    b = _doc(db, "greenhouse", "gh:a:2")
    db.commit()
    n = swarm_db.touch_docs_last_seen(db, [a, a, "nonexistent"])
    assert n == 1
    assert _last_seen(db, a) > "2026-09"
    assert _last_seen(db, b) == "2026-08-25 11:11:00"


def test_ingest_engine_end_to_end(db, tmp_path, monkeypatch):
    # boards: big anthropic-like board (over cap), one failing board, one dropped board
    _board(db, "anthropic", "greenhouse", "anthropic", "resolved")
    _board(db, "flaky", "lever", "flaky", "resolved")
    _board(db, "imc", "greenhouse", "imc", "resolved")
    big = _anthropic_like_board()
    big += [_posting(f"gh:anthropic:x{i}", f"Software Engineer, Platform {i:03d}",
                     date="2026-06-01") for i in range(150)]
    beyond = big[-1]                                   # oldest generic role -> past the cap
    beyond_doc = _doc(db, "greenhouse", beyond["native_id"])
    gone_doc = _doc(db, "greenhouse", "gh:anthropic:closed-role")       # absent tonight
    flaky_doc = _doc(db, "lever", "lv:flaky:1")                          # board fetch fails
    db.commit()
    calls = _fake_fetchers(monkeypatch, {
        "greenhouse": {"anthropic": big, "imc": [_posting("gh:imc:1", "Quant Trader")]},
        "lever": {"flaky": aiohttp.ServerDisconnectedError()},
        "workday": {},
    })
    monkeypatch.setattr(ats_engine, "SEED_BOARDS", {
        "greenhouse": ["anthropic", "imc"],
        "workday": ["novartis:wd3:Novartis_Careers"],
    })
    tbp = tmp_path / "target_boards.json"
    tbp.write_text(json.dumps({"boards": [], "drop": [
        {"org_key": "imc", "provider": "greenhouse", "slug": "imc"},
        {"org_key": "novartis", "provider": "workday", "slug": "novartis:wd3:Novartis_Careers"},
    ]}))
    cfg = {"ats_max_per_board": 150, "ats_probe_per_night": 0,
           "ats_target_boards_path": str(tbp), "sponsor_orgs": []}
    docs = run(ats_engine.ingest_ats_boards(None, cfg))
    titles = [d["title"] for d in docs]
    assert len(docs) == 150
    assert any(t.startswith("Performance Engineer, GPU") for t in titles)
    assert any(t.startswith("Research Engineer, Post-Training Evals") for t in titles)
    assert all(d["extra"]["loc_class"] in ("us", "unknown", "non_us") for d in docs)
    assert ("greenhouse", "imc") not in calls                    # dropped: never fetched
    assert not any(c[0] == "workday" for c in calls)             # dropped seed never registered
    conn = swarm_db.connect(swarm_db.DB_PATH)
    assert _last_seen(conn, beyond_doc) > "2026-09"              # past cap, still refreshed
    assert _last_seen(conn, gone_doc) == "2026-08-25 11:11:00"  # absent -> ages out
    assert _last_seen(conn, flaky_doc) == "2026-08-25 11:11:00" # failed fetch -> untouched
    snap = conn.execute("SELECT n_total, n_relevant FROM board_snapshots "
                        "WHERE org_key='anthropic'").fetchone()
    assert snap[0] == len(big) and snap[1] == len(big) - 30
    assert swarm_db.ats_resolution(conn, "novartis")["workday"][1] == "dropped"
    conn.close()


def test_fetch_passes_timeout(monkeypatch):
    seen = {}

    class Resp:
        status = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        def raise_for_status(self): pass
        async def json(self, content_type=None): return {"jobs": []}

    class Sess:
        def get(self, url, headers=None, **kw):
            seen.update(kw)
            return Resp()

    real_sleep = asyncio.sleep
    monkeypatch.setattr(ats_engine.asyncio, "sleep", lambda s: real_sleep(0))
    tok = ats_engine._REQ_TIMEOUT.set(7)
    try:
        run(ats_engine._fetch(Sess(), "https://x"))
    finally:
        ats_engine._REQ_TIMEOUT.reset(tok)
    assert seen["timeout"].total == 7
    seen.clear()
    run(ats_engine._fetch(Sess(), "https://x"))
    assert "timeout" not in seen


def test_run_discovery_skips_blocked_orgs(db, monkeypatch):
    _org(db, "drw", "DRW", ["ats_seed"])
    _board(db, "drw", "greenhouse", "drw", "dead", "2026-09-01 00:00:00")
    _org(db, "benchling", "Benchling", ["ats_seed"])
    _board(db, "benchling", "greenhouse", "benchling", "dead", "2026-09-01 00:00:00")
    db.commit()
    calls = _fake_fetchers(monkeypatch, {"ashby": {"benchling": [_posting("ab:benchling:1", "MLE")]}})
    newly = run(ats_engine.run_discovery(None, db, {"ats_probe_per_night": 10},
                                         blocked_orgs=frozenset({"drw"})))
    assert newly == [{"org_key": "benchling", "provider": "ashby", "slug": "benchling"}]
    assert not any(slug == "drw" for _, slug in calls)
    # the dead greenhouse row was re-probed too and is now a plain miss
    assert swarm_db.ats_resolution(db, "benchling")["greenhouse"][1] == "miss"


# =========================================================================
# 5. independent-review additions (2026-09-28)
# =========================================================================

@pytest.mark.parametrize("title", [
    "Member of Technical Staff", "Member of Technical Staff - Post-Training",
    "Computational Biologist", "Deployment Strategist"])
def test_title_gate_admits_target_titles(title):
    cfg = json.load(open(os.path.join(os.path.dirname(HERE), "job_swarm_config.json")))
    for terms in (ats_engine.DEFAULT_TITLE_TERMS, cfg["ats_title_terms"]):
        assert any(t in title.lower() for t in terms), (title, terms is ats_engine.DEFAULT_TITLE_TERMS)


@pytest.mark.parametrize("loc,want", [
    ("Remote (US & Canada)", "us"), ("USA & Canada", "us"), ("Remote - US + Canada", "us"),
    ("Remote (EU)", "non_us"), ("Toronto & Montreal", "non_us")])
def test_location_ampersand_lists(loc, want):
    assert ats_engine.location_class(loc) == want


def test_cap_penalty_review_cases():
    pen = lambda t, d="": ats_engine.cap_penalty({"title": t, "location": "Boston, MA", "description": d})
    assert pen("Technical Staff - Evals") == pen("Research Engineer, Evals")   # 'staff' here is not senior
    assert pen("Quantum Error Correction Scientist") <= 1
    assert pen("Applied Scientist") <= 1
    assert pen("Protein Purification Scientist") > 1                           # bench, not target
    assert ats_engine.min_years_required("10+ years' experience in ML") == 10


def test_probe_blocked_orgs_board_vs_org_drops():
    tb = {"boards": [{"org_key": "pulse", "provider": "ashby", "slug": "pulse"}],
          "drop": [
              {"org_key": "mistral", "provider": "lever", "slug": "mistral", "reason": "dead: API returns 404"},
              {"org_key": "essentialai", "provider": "greenhouse", "slug": "essential",
               "reason": "slug collision: Essential Anesthesia"},
              {"org_key": "pulse", "provider": "greenhouse", "slug": "pulse", "reason": "off-lane"},
              {"org_key": "optiver", "provider": "greenhouse", "slug": "optiver",
               "reason": "trading desk not in the ML-heavy quant allowlist"},
              {"org_key": "pfizer", "provider": "workday", "slug": "pfizer:wd1:X",
               "reason": "big-pharma Workday board (binding drop)"}]}
    b = ats_engine.probe_blocked_orgs(tb, {"ats_probe_block_orgs": ["drw"]})
    assert b == frozenset({"optiver", "pfizer", "drw"})


def test_dropped_row_does_not_freeze_org_out_of_discovery(db):
    # Mistral: only a board-level dropped row (dead lever slug)
    _org(db, "mistral", "Mistral AI", ["ats_seed"])
    _board(db, "mistral", "lever", "mistral", "dropped", "2026-05-01 00:00:00")
    # Essential AI: collision drop on greenhouse + clean misses elsewhere
    _org(db, "essentialai", "Essential AI", ["yc"])
    _board(db, "essentialai", "greenhouse", "essential", "dropped", "2026-09-01 00:00:00")
    _board(db, "essentialai", "ashby", "essentialai", "miss", "2026-09-01 00:00:00")
    db.commit()
    assert "mistral" in [o["org_key"] for o in swarm_db.stale_miss_orgs(db, 10)]
    assert "essentialai" in [o["org_key"] for o in ats_engine.slug_v2_backlog(db, 10, ())]


def test_dropped_provider_skipped_when_org_reprobed(db, monkeypatch):
    _org(db, "essentialai", "Essential AI", ["yc"])
    _board(db, "essentialai", "greenhouse", "essential", "dropped")
    db.commit()
    calls = _fake_fetchers(monkeypatch, {"ashby": {"essential-ai": [_posting("ab:e:1", "Research Engineer")]}})
    newly = run(ats_engine._probe_org(None, {"org_key": "essentialai", "display_name": "Essential AI"}, db))
    assert newly == [{"org_key": "essentialai", "provider": "ashby", "slug": "essential-ai"}]
    assert not any(p == "greenhouse" for p, _ in calls)
    assert swarm_db.ats_resolution(db, "essentialai")["greenhouse"][1] == "dropped"


def test_error_retry_phase_capped_at_half_budget(db, monkeypatch):
    for i in range(10):
        _org(db, f"err{i}", f"Err{i} Labs", ["hn_hiring"])
        _board(db, f"err{i}", "greenhouse", f"err{i}labs", "error", "2026-09-01 00:00:00")
    for i in range(10):
        _org(db, f"new{i}", f"New{i} AI", ["yc"])
    db.commit()
    _fake_fetchers(monkeypatch, {})
    run(ats_engine.run_discovery(None, db, {"ats_probe_per_night": 6}))
    still_err = sum(1 for i in range(10)
                    if swarm_db.ats_resolution(db, f"err{i}")["greenhouse"][1] == "error")
    probed_new = sum(1 for i in range(10) if swarm_db.ats_resolution(db, f"new{i}"))
    assert still_err == 7 and probed_new == 3
