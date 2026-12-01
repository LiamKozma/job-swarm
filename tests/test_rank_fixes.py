"""Unit tests for the 2026-09-28 ranking/queue fixes in js_graph.py.

Run from the repo root:  python3 -m pytest tests/test_rank_fixes.py -q
(or python3 -m unittest tests.test_rank_fixes). Cluster-only imports
(langgraph, hmmlearn via trajectory_engine, sentence-transformers via
profile_engine) are stubbed when missing, so this runs on a laptop.

Fixtures are real titles / locations / requirement lines from the audit's
graded ITEMS.json reports (2026-09-20..28).
"""
import importlib
import json
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from datetime import datetime

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _import_js_graph():
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)

    def _stub(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    try:
        import langgraph.graph  # noqa: F401
    except Exception:
        class _SG:
            def __init__(self, *a, **k): pass
            def add_node(self, *a, **k): pass
            def add_edge(self, *a, **k): pass
            def compile(self): return None
        g = _stub("langgraph.graph", StateGraph=_SG, END="END", START="START")
        _stub("langgraph").graph = g
    for name in ("trajectory_engine", "profile_engine", "ingest_engines",
                 "js_state", "swarm_db"):
        try:
            importlib.import_module(name)
        except Exception:
            attrs = {"latest_ingest_payload": lambda *a, **k: None,
                     "JobSwarmState": dict,
                     "PROFILE_DIR": "/nonexistent-profile-dir"}
            _stub(name, **attrs)
    return importlib.import_module("js_graph")


J = _import_js_graph()
# The built-in fallback used when target_boards.json is not deployed.
NO_BOARDS = J._load_target_boards("/nonexistent/target_boards.json")


def _boards():
    """The real target_boards.json when it is deployed next to the code,
    else the built-in fallback (both paths must give the same verdicts on
    these fixtures)."""
    return J._load_target_boards(os.path.join(CODE_DIR, "target_boards.json"))


def gate(title, loc, text="", org="x", boards=None):
    p = {"title": title, "org_key": org, "extra": {"location": loc}}
    return J._posting_gate(p, text, boards if boards is not None else _boards())


# ---------------------------------------------------------------------------
class TestUSDetector(unittest.TestCase):
    US = ["San Francisco", "San Francisco office", "New York, NY",
          "North Chicago, us", "Remote, SF, NYC", "Remote (New York)",
          "Remote (US)", "US Remote", "Remote - US",
          "Remote-Friendly US / San Francisco",
          "San Francisco, CA | New York City, NY",
          "Emeryville, California, United States; On-site",
          "United States - New York - Pearl River",
          "San Francisco Bay Area or New York City",
          "Livingston, NJ / New York, NY / Sunnyvale, CA / Bellevue, WA",
          "London; New York, NY",                       # multi-location: any US
          "London, UK; Ontario, CAN; Remote-Friendly, United States",
          "Cambridge, MA", "Athens, GA", "Seattle, WA", "Vancouver, WA",
          "Washington, DC", "Fort McNair, District of Columbia", "sf", "NYC"]
    NON_US = ["Gift City", "Remoto", "Remote (EMEA)", "Middle East", "Ottawa",
              "Florianopolis, Santa Catarina, Brasil", "Basel (City)",
              "Limerick", "Munich", "Munich, Germany", "Finland", "Nice",
              "Montreal", "London, UK", "Toronto, ON", "Toronto, CA",
              "Bangalore, IN", "Vancouver, BC", "Athens",
              "Bogota D.C. / DC / Colombia; Mexico City / CDMX / Mexico"]
    UNKNOWN = ["", None, "Remote", "Hybrid", "2 Locations",
               "North America [Remote]", "Cambridge"]

    def test_us(self):
        for loc in self.US:
            self.assertTrue(J._us_location(loc)[0], loc)

    def test_non_us(self):
        for loc in self.NON_US:
            self.assertFalse(J._us_location(loc)[0], loc)

    def test_unknown_is_not_us(self):
        for loc in self.UNKNOWN:
            ok, how = J._us_location(loc)
            self.assertFalse(ok, loc)
            self.assertEqual(how, "unknown", loc)

    def test_bare_remote_needs_us_only_body(self):
        self.assertTrue(J._us_location(
            "Remote", "AI Engineer", "Candidates must be based in the United "
            "States.")[0])
        self.assertTrue(J._us_location(
            "Remote", "AI Engineer", "This is a remote (US) role.")[0])
        # Mastra: "North American and European time zones" is not US-only
        self.assertFalse(J._us_location(
            "Remote", "Customer Engineer", "Fully remote. Most of us work "
            "across North American and European time zones.")[0])
        # US language + worldwide -> not US-only
        self.assertFalse(J._us_location(
            "Remote", "X", "Work from anywhere in the world; US time zones "
            "preferred.")[0])
        # a named non-US place is never rescued by body text
        self.assertFalse(J._us_location(
            "Remote (EMEA)", "X", "must be based in the United States")[0])

    def test_title_tail_location(self):
        self.assertTrue(J._us_location("", "Research Engineer - New York")[0])
        self.assertFalse(J._us_location(
            "Hybrid", "Principal Customer Engineer - Toronto Canada - Hybrid")[0])

    def test_geo_ok_wrapper_for_discovery(self):
        self.assertTrue(J._geo_ok("Seattle, WA"))
        self.assertFalse(J._geo_ok("Remote - India"))
        self.assertFalse(J._geo_ok(None))       # unknown no longer passes


# ---------------------------------------------------------------------------
class TestAuditRejectsExcluded(unittest.TestCase):
    """Every audit posting graded reject for geography / bench / seniority /
    recruiter is excluded (or, where Liam's binding 3-4-years rule applies,
    kept with a STRETCH tag - asserted separately below)."""

    GEOGRAPHY = [
        ("Central Trading Analyst - Gift City", "Gift City", "towerresearchcapital"),
        ("Analista De Riscos De Modelos PL - Validação de modelos - Remoto", "Remoto", "stone"),
        ("Especialista De Riscos De Modelos- Validação de modelos - Remoto", "Remoto", "stone"),
        ("[GenAI] Software Engineer III - híbrido Florianópolis - Florianopolis, Santa Catarina, Brasil",
         "Florianopolis, Santa Catarina, Brasil", "stone"),
        ("[GenAI] Sênior Software Engineer - híbrido Florianópolis  - Florianopolis",
         "Florianopolis, Santa Catarina, Brasil", "stone"),
        ("Forward Deployed Engineer, EMEA - Remote (EMEA)", "Remote (EMEA)", "brainbaselabs"),
        ("Forward Deployed Engineer, Infrastructure Specialist (Middle East)", "Middle East", "cohere"),
        ("Forward Deployed Engineer, Sovereign AI - Ottawa", "Ottawa", "cohere"),
        # non-US stretch/apply items the old Europe allow-list admitted
        ("Junior AI Engineer - Model Training & Deployment - Munich", "Munich", "clera"),
        ("Applied AI Engineer, Startups (Codex) - Munich, Germany", "Munich, Germany", "openai"),
        ("Associate Solutions Architect - London, UK", "London, UK", "anthropic"),
        ("Quality Engineer, Data Center Operations  - Finland", "Finland", "xtxmarketstechnologies"),
        ("SEO & AI Content Specialist - Nice", "Nice", "pennylane"),
    ]
    BENCH = [
        ("Scientist I - Worcester, us", "Worcester, us", "abbvie",
         "experience in mammalian cell culture and demonstrate good aseptic "
         "technique. Maintain laboratory equipment."),
        ("Associate Scientist II, Biology - Camridge, MA United States",
         "Camridge, MA United States", "alnylampharmaceuticals",
         "developing and executing in vitro cell-based assays, executing "
         "studies in in vivo rodent disease models"),
        ("Associate Scientist-Sample Logistics - United States - New York - Pearl River",
         "United States - New York - Pearl River", "pfizer", ""),
        ("Associate scientist, Vaccines, Research & Development - United States",
         "United States - New York - Pearl River", "pfizer",
         "This is a highly hands-on laboratory role"),
        ("Associate Scientist, Reagent Logistics - United States - New York",
         "United States - New York - Pearl River", "pfizer", ""),
        ("Senior Research Associate - Technology Development - Emeryville",
         "Emeryville, California, United States; On-site", "profluent", ""),
        ("Research Scientist II - Basel (City)", "Basel (City)", "novartis", ""),
        ("Temp - Associate Process Scientist - Limerick", "Limerick", "regeneron", ""),
    ]
    SENIORITY = [
        ("Senior Forward Deployed Engineer - San Francisco", "San Francisco", "clera", ""),
        ("Senior Account Solutions Architect - San Francisco, CA", "San Francisco, CA", "coreweave", ""),
        ("Research Manager - San Francisco", "San Francisco", "hud", ""),
        ("Agent Engineer (Senior) - United States", "United States", "jeevyfabrication", ""),
        ("Principal Customer Engineer, Central Majors - Toronto Canada - Hybrid", "Hybrid", "cloudflare", ""),
        ("Applied AI Architect, Public Sector  - San Francisco, CA | New York City, NY",
         "San Francisco, CA | New York City, NY", "anthropic",
         "You may be a good fit if you have: US Secret Clearance preferred for "
         "working with defense tech customers Prior work in government "
         "preferred 5+ years of experience in technical customer-facing roles "
         "such as Solutions Architect, Sales Engineer, or Technical Account "
         "Manager"),
        ("Applied AI Engineer, Startups - London, UK", "London, UK", "anthropic", ""),
        ("Forward Deployed Engineer - New York, New York, United States",
         "New York, New York, United States", "schonfeld", ""),     # trading desk
        ("Agentic System Developer - New York", "New York",
         "towerresearchcapital", "5 years of experience building systems"),
    ]
    RECRUITER = [
        ("Early Career Talent Partner- Trading - Chicago, Illinois", "Chicago, Illinois",
         "belvederetrading", "2+ years recruitment experience"),
        ("Technical Recruiter | Engineering  - New York, NY (HQ)", "New York, NY (HQ)", "ramp", ""),
        ("Talent Engineer - San Francisco", "San Francisco", "hud", ""),
    ]

    def _assert_excluded(self, rows, boards):
        for row in rows:
            title, loc, org = row[:3]
            text = row[3] if len(row) > 3 else ""
            r = gate(title, loc, text, org, boards)
            self.assertFalse(r["keep"], f"{title} -> {r}")
            self.assertFalse(r["program"], title)

    def test_geography(self):
        self._assert_excluded(self.GEOGRAPHY, _boards())
        self._assert_excluded(self.GEOGRAPHY, NO_BOARDS)

    def test_bench(self):
        for b in (_boards(), NO_BOARDS):
            self._assert_excluded(self.BENCH, b)
            # US bench items are excluded as BENCH, not by luck of geography
            t, loc, org, text = self.BENCH[0]
            r = gate(t, loc, text, org, b)
            self.assertIn(r["reason"], ("bench", "lane:big-pharma"))

    def test_seniority(self):
        self._assert_excluded(self.SENIORITY, _boards())
        self._assert_excluded(self.SENIORITY, NO_BOARDS)

    def test_recruiter(self):
        self._assert_excluded(self.RECRUITER, NO_BOARDS)
        t, loc, org, text = self.RECRUITER[0]
        r = gate(t, loc, text, org, NO_BOARDS)
        self.assertEqual(r["reason"], "recruiter")

    def test_three_to_four_years_is_stretch_not_excluded(self):
        # Graded 'seniority' by the auditor, but Liam's binding rule is
        # >=5 years -> exclude, 3-4 -> STRETCH tag.
        r = gate("Forward Deployed Agentic Engineer - San Francisco Office",
                 "San Francisco Office",
                 "What you bring ~4+ years of technical experience, with a "
                 "track record of shipping useful agents.", "gumloop", NO_BOARDS)
        self.assertTrue(r["keep"])
        self.assertTrue(r["tags"] and r["tags"][0].startswith("STRETCH(4+"))
        r = gate("Forward Deployed Engineer  - San Francisco", "San Francisco",
                 "Core Requirements Sales Engineering Acumen: 3+ years of "
                 "technical pre-sales experience partnering with sales teams.",
                 "guild", NO_BOARDS)
        self.assertTrue(r["keep"])
        self.assertTrue(r["tags"][0].startswith("STRETCH(3+"))


# ---------------------------------------------------------------------------
class TestMustSurvive(unittest.TestCase):
    SURVIVORS = [
        ("Forward Deployed Engineer - San Francisco", "San Francisco", "sim",
         "New graduates are welcome. You will deploy AI agents with customers."),
        ("Research Engineer, Privacy and Anonymization - San Francisco",
         "San Francisco", "hud",
         "We prioritize technical aptitude and learning potential over years "
         "of experience."),
        ("Research Engineer - ML Infrastructure - San Francisco office",
         "San Francisco office", "chaidiscovery",
         "Build training and inference infrastructure for our models. Work "
         "with wet lab scientists who run assays on our designs."),
        ("GPU Performance Software Engineer - New York, NY", "New York, NY",
         "coreweave", "Profile and optimize CUDA kernels; Kubernetes a plus."),
        ("Applied Research - Forward-Deployed - San Francisco", "San Francisco",
         "primeintellect", "Work with customers on RL and evals."),
        ("Software Engineer, Computational Policy Lab - Cambridge, us",
         "Cambridge, us", "harvarduniversity", "2 years of experience with "
         "GenAI pipelines."),
    ]

    def test_survive_gates(self):
        for b in (_boards(), NO_BOARDS):
            for title, loc, org, text in self.SURVIVORS:
                r = gate(title, loc, text, org, b)
                self.assertTrue(r["keep"], f"{title} -> {r}")

    def test_prime_intellect_kept_under_90d_routed_out_past_it(self):
        # Provider publish date 2026-07-08: 82 days on 09-28 stays in the
        # daily pool (freshness decay ranks it down); past the 90-day
        # cutoff it moves to the weekly digest's long-open list.
        p = {"title": "Applied Research - Forward-Deployed - San Francisco",
             "org_key": "primeintellect", "doc_id": "pi", "date": "2026-07-08",
             "extra": {"location": "San Francisco"}}
        kept, progs, long_open, stats = J._gate_pool(
            [p], {"pi": ""}, {}, NO_BOARDS, now=datetime(2026, 9, 28))
        self.assertEqual([q["doc_id"] for q in kept], ["pi"])
        kept, progs, long_open, stats = J._gate_pool(
            [p], {"pi": ""}, {}, NO_BOARDS, now=datetime(2026, 10, 15))
        self.assertEqual(kept, [])
        self.assertEqual([q["doc_id"] for q in long_open], ["pi"])


# ---------------------------------------------------------------------------
class TestPrograms(unittest.TestCase):
    def test_fellowships_routed_to_programs(self):
        for title, loc, text in [
                ("Research Fellow - San Francisco", "San Francisco",
                 "12-16 week fellowship. As a Research Intern you will..."),
                ("Anthropic Fellows Program, ML Systems & Performance",
                 "London, UK; Ontario, CAN; Remote-Friendly, United States", ""),
                ("AI Research Resident - New York City", "New York City", ""),
                ("AI in Residence, Computational Protein Design", "Seattle, WA", ""),
                ("Machine Learning Engineer", "San Francisco",
                 "This is a 12-week contract engagement.")]:
            r = gate(title, loc, text, "x", NO_BOARDS)
            self.assertTrue(r["program"], title)
            self.assertFalse(r["keep"], title)

    def test_non_programs(self):
        for title in ("Contract Student Worker - Data Scientist - Foster City, CA",
                      "Smart Contract Engineer - New York",
                      "Resident Solutions Architect - New York",
                      "Software Engineer (Contract-to-Hire) - New York"):
            r = gate(title, "New York, NY", "", "x", NO_BOARDS)
            self.assertFalse(r["program"], title)
        r = gate("Contract Student Worker - Data Scientist - Foster City, CA",
                 "Foster City, CA", "", "zoox", NO_BOARDS)
        self.assertEqual(r["reason"], "intern")

    def test_non_us_program_not_listed(self):
        r = gate("Research Fellow", "London, UK", "", "x", NO_BOARDS)
        self.assertFalse(r["program"])


# ---------------------------------------------------------------------------
class TestLanes(unittest.TestCase):
    def test_trading_desk_and_big_pharma_dropped(self):
        self.assertEqual(gate("Software Engineer", "Chicago, IL", "",
                              "belvederetrading", NO_BOARDS)["reason"],
                         "lane:trading-desk")
        self.assertEqual(gate("Associate, Data Sciences II - North Chicago, us",
                              "North Chicago, us", "", "abbvie", NO_BOARDS)["reason"],
                         "lane:big-pharma")

    def test_quant_ml_allowlist_narrowed(self):
        self.assertEqual(gate("Compiler Engineer", "New York, NY", "",
                              "janestreet", NO_BOARDS)["reason"],
                         "lane:quant-non-ml")
        self.assertTrue(gate("Machine Learning Engineer", "New York, NY", "",
                             "janestreet", NO_BOARDS)["keep"])

    def test_quantum_narrowed(self):
        self.assertEqual(gate("Laser Engineer", "Boulder, CO", "",
                              "atomcomputing", NO_BOARDS)["reason"],
                         "lane:quantum-non-software")
        self.assertTrue(gate("Quantum Error Correction Software Engineer",
                             "Boulder, CO", "", "atomcomputing", NO_BOARDS)["keep"])

    def test_boards_file_absent(self):
        b = J._load_target_boards("/nonexistent/target_boards.json")
        self.assertFalse(b["present"])
        self.assertEqual(b["lane"].get("janestreet"), "quant_ml")

    def test_boards_file_drop_reason_filter(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "target_boards.json")
            with open(path, "w") as f:
                json.dump({"boards": [{"org_key": "sim", "lane": "devtools_eval"}],
                           "drop": [{"org_key": "harvarduniversity", "reason":
                                     "smartrecruiters board off-lane / non-US"},
                                    {"org_key": "pennylane", "reason":
                                     "slug collision: Pennylane SAS"}],
                           "programs": [{"org": "MATS", "name": "MATS",
                                         "url": "https://www.matsprogram.org"}]}, f)
            b = J._load_target_boards(path)
        self.assertTrue(b["present"])
        self.assertNotIn("harvarduniversity", b["drop"])   # 'recruiters' != recruiter
        self.assertIn("pennylane", b["drop"])
        self.assertEqual(b["lane"]["sim"], "devtools_eval")


# ---------------------------------------------------------------------------
class TestYearsOfExperience(unittest.TestCase):
    def test_cases(self):
        f = J._required_yoe
        self.assertEqual(f("Requirements: 5+ years of experience in Python.")[0], 5)
        self.assertEqual(f("Tenure: 2–4+ years of experience as a professional "
                           "software engineer")[0], 2)
        hard, soft = f("Preferred qualifications: 5+ years of experience with Go.")
        self.assertEqual((hard, soft), (0, 5))
        hard, soft = f("7+ years of experience building ML systems is a plus.")
        self.assertEqual((hard, soft), (0, 7))
        self.assertEqual(f("Bachelor's degree with 5+ years of experience or "
                           "Master's degree with 3+ years of experience.")[0], 3)
        self.assertEqual(f("Two or more years of experience with SQL.")[0], 2)

    def test_gate_thresholds(self):
        self.assertTrue(gate("Software Engineer", "New York, NY",
                             "5+ years of experience required.")["reason"]
                        .startswith("yoe>=5"))
        r = gate("Software Engineer", "New York, NY",
                 "3+ years of experience building backends.")
        self.assertTrue(r["keep"] and r["tags"][0].startswith("STRETCH(3+"))


# ---------------------------------------------------------------------------
class TestGhostAndLiveness(unittest.TestCase):
    def test_ghost_stats(self):
        rows = [
            # long-open, never closes -> risk
            {"org_key": "mill", "n": 10, "n_long": 8, "n_closed": 0,
             "closed_days": None, "n_mill": 0},
            # long-open but turns roles over -> not risk (OpenAI-like)
            {"org_key": "lab", "n": 130, "n_long": 99, "n_closed": 90,
             "closed_days": "30.0,45.5,120.0", "n_mill": 0},
            # too few postings -> not risk
            {"org_key": "tiny", "n": 5, "n_long": 5, "n_closed": 0,
             "closed_days": None, "n_mill": 0},
            # repost mill -> risk
            {"org_key": "rep", "n": 8, "n_long": 1, "n_closed": 4,
             "closed_days": "10,20,30,40", "n_mill": 3},
        ]
        # Closure window not mature yet (tracking began 2026-09-28): no tags.
        early = J._ghost_stats_from_rows(rows, now=datetime(2026, 9, 29))
        self.assertFalse(any(v["risk"] for v in early.values()))
        s = J._ghost_stats_from_rows(rows, now=datetime(2026, 10, 20))
        self.assertTrue(s["mill"]["risk"])
        self.assertFalse(s["lab"]["risk"])
        self.assertEqual(s["lab"]["median_closed_days"], 45.5)
        self.assertFalse(s["tiny"]["risk"])
        self.assertTrue(s["rep"]["risk"])

    def test_ghost_risk_downweights(self):
        base = {"align": 1.0, "title": "Backend Engineer", "extra": {}}
        risky = {"align": 1.0, "title": "Backend Engineer",
                 "extra": {"ghost_risk": {"n": 10, "long_share": 0.8}}}
        self.assertAlmostEqual(J._score_posting(risky) / J._score_posting(base),
                               J._GHOST_RISK_MULT)

    def test_skip_tags(self):
        self.assertFalse(J._SKIP_TAG_RE.search("12d GHOST-RISK(80% of 10 open>60d)"))
        self.assertTrue(J._SKIP_TAG_RE.search("12d GHOST"))
        self.assertTrue(J._SKIP_TAG_RE.search("12d EVERGREEN PRIORITY-LANE"))

    def test_live_sql(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE docs (doc_id TEXT, org_key TEXT, source TEXT,"
                     " added_at TEXT, last_seen_at TEXT)")
        rows = [
            ("a1", "a", "ats_jobs", "-1 hours"),     # in board a's latest fetch
            ("a2", "a", "ats_jobs", "-25 hours"),    # dropped off board a
            ("b1", "b", "ats_jobs", "-25 hours"),    # board b fetch failed tonight
            ("b2", "b", "ats_jobs", "-27 hours"),    # same (older) fetch of b: slack
            ("c1", "c", "ats_jobs", "-60 hours"),    # board dead 2+ nights
            ("r1", "", "remoteok", "-2 hours"),
            ("r2", "", "remoteok", "-30 hours"),
        ]
        for did, org, src, off in rows:
            conn.execute("INSERT INTO docs VALUES (?,?,?,datetime('now','-90 days'),"
                         "datetime('now', ?))", (did, org, src, off))
        live = J._live_doc_ids(conn, ("ats_jobs", "remoteok"))
        self.assertEqual(live, {"a1", "b1", "b2", "r1"})

    def test_publish_age(self):
        now = datetime(2026, 9, 28)
        self.assertAlmostEqual(J._publish_age_days({"date": "2026-07-08"}, now), 82.0)
        self.assertIsNone(J._publish_age_days({"date": None}, now))


# ---------------------------------------------------------------------------
class TestRerankAndScore(unittest.TestCase):
    def test_blend_keeps_score_order_coherent(self):
        # the model puts the 0.64 fellowship first, Sim (1.07) last
        items = [{"score": s, "name": n} for n, s in
                 [("fellow", 0.64), ("mid", 0.80), ("sim", 1.07)]]
        J._blend_rerank(items)
        items.sort(key=lambda p: p["score"], reverse=True)
        self.assertEqual(items[0]["name"], "sim")          # can't be overridden
        scores = [p["score"] for p in items]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for p in items:
            self.assertLessEqual(abs(p["score"] / p["score_pre_rerank"] - 1),
                                 J._RERANK_WEIGHT + 1e-9)
        # near-tie: the model may break it
        tie = [{"score": 0.80}, {"score": 0.81}]
        J._blend_rerank(tie)
        self.assertGreater(tie[0]["score"], tie[1]["score"])

    def test_requirements_excerpt(self):
        text = ("About AfterQuery. " + "We are YC's fastest unicorn. " * 20 +
                "Qualifications: PhD, MD, JD, or equivalent advanced degree. "
                "12-16 week fellowship.")
        ex = J._requirements_excerpt(text, "Research Fellow")
        self.assertTrue(ex.startswith("Qualifications"))
        self.assertIn("PhD, MD, JD", ex)
        self.assertLessEqual(len(ex), 600)

    def test_persona(self):
        self.assertNotIn("BELOW research-scientist", J._RERANK_SYSTEM_PROMPT)
        self.assertIn("GPU and LLM systems engineer", J.CANDIDATE_PERSONA)
        with tempfile.TemporaryDirectory() as d:
            tex = os.path.join(d, "resume.tex")
            with open(tex, "w") as f:
                f.write("\\section{Summary}\nM.S. Statistics. GPU and LLM "
                        "systems engineer: vLLM pipelines.\n\\section{Skills}\n"
                        "\\skills{LLM Systems}{vLLM serving}\n\\end{document}")
            old = os.environ.get("JOB_SWARM_RESUME_TEX")
            os.environ["JOB_SWARM_RESUME_TEX"] = tex
            try:
                persona = J._candidate_persona()
            finally:
                if old is None:
                    os.environ.pop("JOB_SWARM_RESUME_TEX", None)
                else:
                    os.environ["JOB_SWARM_RESUME_TEX"] = old
        self.assertIn("From the current resume", persona)
        self.assertIn("vLLM serving", persona)
        self.assertIn("TOP lanes", persona)

    def test_score_posting_changes(self):
        tp = {"align": 1.0, "title": "Early Career Talent Partner- Trading", "extra": {}}
        self.assertAlmostEqual(J._score_posting(tp), 1.0)     # no x1.15 boost
        # non-US x0.80 is gone (the pool is US-only by construction)
        self.assertAlmostEqual(J._score_posting(
            {"align": 1.0, "title": "Backend Engineer",
             "extra": {"location": "Munich"}}), 1.0)
        # priority lane now covers research engineer / GPU / inference
        for t in ("Research Engineer - ML Infrastructure",
                  "GPU Performance Software Engineer",
                  "Software Engineer, Inference AI/ML"):
            self.assertTrue(J._PRIORITY_LANE_RE.search(t), t)
        self.assertLess(J._score_posting(
            {"align": 1.0, "title": "Quantitative Researcher", "extra": {}}), 1.0)

    def test_cuda_and_llm_serving_not_gaps(self):
        self.assertEqual(J._substance_penalty(
            "Write custom CUDA kernels and Triton kernels; kernel-level "
            "optimization of vLLM serving.", "GPU Performance Engineer"),
            (1.0, []))
        self.assertEqual(J._hard_constraints(
            "2+ years serving LLMs at scale with vLLM.", "Inference Engineer")[1], [])
        mult, reasons = J._hard_constraints(
            "2+ years of experience training LLMs.", "Research Engineer")
        self.assertTrue(reasons)          # pre-training LLMs is still a gap


# ---------------------------------------------------------------------------
class TestProgramsWeekly(unittest.TestCase):
    def test_written_monday_or_stale(self):
        with tempfile.TemporaryDirectory() as d:
            boards = {"programs": [{"org": "MATS", "name": "ML Alignment & "
                                    "Theory Scholars", "url": "https://www.matsprogram.org",
                                    "cadence": "annual"}]}
            live = [{"org_key": "afterquery", "title": "Research Fellow - San Francisco",
                     "url": "https://jobs.ashbyhq.com/afterquery/x", "date": "2026-09-15",
                     "extra": {"location": "San Francisco"}}]
            monday = datetime(2026, 9, 28)             # a Monday
            path = J._write_programs_weekly(d, live, [], boards, {}, now=monday)
            self.assertTrue(path and os.path.exists(path))
            body = open(path).read()
            self.assertIn("Research Fellow", body)
            self.assertIn("MATS", body)
            tuesday = datetime(2026, 9, 29)
            self.assertEqual(J._write_programs_weekly(d, live, [], boards, {},
                                                      now=tuesday), "")
            # absent boards file: still writes, says so
            os.remove(path)
            path = J._write_programs_weekly(d, [], [], {"programs": []}, {},
                                            now=tuesday)
            self.assertIn("not deployed", open(path).read())


# ---------------------------------------------------------------------------
@unittest.skipUnless(os.environ.get("RANKFIX_ITEMS_DOCS"),
                     "set RANKFIX_ITEMS_DOCS to the audit items_docs.jsonl + grades")
class TestAuditFixtureFile(unittest.TestCase):
    """Optional: re-grade the full audit fixture (69 postings) when the
    scratch files are available."""

    def test_full_fixture(self):
        rows = [json.loads(line) for line in open(os.environ["RANKFIX_ITEMS_DOCS"])
                if line.startswith("{")]
        grades = {}
        exec(open(os.environ["RANKFIX_GRADES"]).read(), grades)
        G = grades["G"]
        allowed_kept = {"4095b81bdf", "66d175fcb5",   # 3-4 yrs -> STRETCH
                        "9666a3cfac", "a5a2cbd3f1",   # no years/title signal
                        "b3ea599a64"}                 # (Gumloop pre-sales, insitro 2-4+, Polymarket)
        for r in rows:
            g = G.get(r["doc_id"][:10])
            if not g or g[0] != "reject" or g[1] not in (
                    "geography", "bench", "seniority"):
                continue
            p = {"title": r["title"], "org_key": r["org_key"],
                 "extra": r.get("extra") or {}}
            res = J._posting_gate(p, r.get("text") or "", _boards())
            if r["doc_id"][:10] in allowed_kept:
                continue
            self.assertFalse(res["keep"], r["title"])


# ---------------------------------------------------------------------------
class TestReviewFixes(unittest.TestCase):
    """Independent-review regressions (2026-09-28), from live-pool postings."""

    def _gate(self, title, loc, text="", source="ats_jobs", org="acme", **ex):
        p = {"title": title, "org_key": org, "source": source,
             "extra": dict(location=loc, **ex)}
        return J._posting_gate(p, text, NO_BOARDS)

    def test_degree_alternative_needs_its_own_degree(self):
        # Junk leak: the 2nd mention borrowed the 1st mention's degree and
        # min() turned a 6-year requirement into 2.
        self.assertEqual(J._required_yoe(
            "Bachelor's degree in Computer Science and 6+ years of experience,"
            " 2+ years of experience in ML.")[0], 6)
        self.assertEqual(J._required_yoe(
            "MS or PhD in CS with 5+ years of experience in ML, including 2+ "
            "years of experience with LLMs.")[0], 5)
        # the real alternative still takes the MS bar
        self.assertEqual(J._required_yoe(
            "BS + 5 years of experience or MS + 3 years of experience.")[0], 3)

    def test_degree_preferred_does_not_soften_years(self):
        self.assertEqual(J._required_yoe(
            "5+ years of experience in ML engineering, PhD preferred."), (5, 0))
        self.assertEqual(J._required_yoe(
            "5+ years of experience preferred."), (0, 5))

    def test_company_prose_years_ignored(self):
        self.assertEqual(J._required_yoe(
            "No rip-and-replace, no throwing away 20 years of muscle "
            "memory.")[0], 0)
        r = self._gate("Founding Engineer - San Francisco", "San Francisco",
                       "No throwing away 20 years of muscle memory.")
        self.assertTrue(r["keep"], r)

    def test_entry_level_title_is_stretch_not_excluded(self):
        r = self._gate("AI Engineer - Entry to Expert Level (Maryland)",
                       "Fort Meade, Maryland",
                       "Expert: a Bachelor's degree plus 8 years of relevant "
                       "experience.", source="usajobs")
        self.assertTrue(r["keep"], r)
        self.assertTrue(r["tags"] and r["tags"][0].startswith("STRETCH"))

    def test_usajobs_multiple_locations_is_us(self):
        r = self._gate("Data Scientist - Agricultural Marketing Service "
                       "(Multiple Locations)", "Multiple Locations",
                       source="usajobs")
        self.assertTrue(r["keep"], r)
        self.assertEqual(r["geo"], "usajobs")
        # a named overseas duty station is still excluded
        r = self._gate("Computer Scientist", "Ramstein AB, Germany",
                       source="usajobs")
        self.assertFalse(r["keep"])
        # the same "Multiple Locations" on a company board stays unknown
        self.assertFalse(self._gate("Data Scientist", "Multiple Locations")["keep"])

    def test_usajobs_past_close_date_dropped(self):
        now = datetime(2026, 9, 28, 21, 0)
        mk = lambda cd: {"doc_id": cd, "title": "Data Scientist",
                         "org_key": "va", "source": "usajobs",
                         "date": "2026-09-20",
                         "extra": {"location": "Albuquerque, New Mexico",
                                   "close_date": cd}}
        kept, _, _, stats = J._gate_pool(
            [mk("2026-09-25"), mk("2026-10-15")], {}, {}, NO_BOARDS, now=now)
        self.assertEqual([p["doc_id"] for p in kept], ["2026-10-15"])
        self.assertEqual(stats.get("closed (close_date passed)"), 1)

    def test_clinical_lab_scientist_is_bench(self):
        for t in ("Clinical Laboratory Scientist - Microbiology - Veterans "
                  "Health Administration (Fayetteville, Arkansas)",
                  "Clinical Lab Scientist - Veterans Health Administration "
                  "(Dayton, Ohio)",
                  "Medical Technologist (Night Shift)"):
            r = self._gate(t, "Dayton, Ohio", source="usajobs")
            self.assertEqual(r["reason"], "bench", t)
        # computational clinical roles survive
        r = self._gate("Data Scientist - Clinical Machine Learning",
                       "Memphis, TN")
        self.assertTrue(r["keep"], r)

    def test_chair_and_tlm_are_senior(self):
        for t in ("Chair & Member - Department of Biostatistics",
                  "TLM, Production Engineering"):
            self.assertEqual(self._gate(t, "New York, NY")["reason"],
                             "seniority-title", t)
        # Member of Technical Staff is NOT senior
        self.assertTrue(self._gate("Member of Technical Staff - Inference",
                                   "San Francisco")["keep"])

    def test_gate_survives_odd_shapes(self):
        for p in ({"title": None, "extra": None},
                  {"title": "ML Engineer", "extra": {"location": None}},
                  {"title": "ML Engineer – São Paulo", "extra": {"location": 7}},
                  {"title": "Ingénieur ML", "extra": {"location": ["SF", "NYC"]}}):
            r = J._posting_gate(p, None, NO_BOARDS)
            self.assertIn("keep", r)
        kept, progs, lo, stats = J._gate_pool(
            [{"doc_id": "x", "title": "ML Engineer", "extra": None,
              "date": None}], {"x": None}, None, NO_BOARDS)
        self.assertEqual(stats["kept"], 0)   # no location -> unknown


if __name__ == "__main__":
    unittest.main()
