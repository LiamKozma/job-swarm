"""Regression fixtures from the 2026-09-29 gap audit (first post-fix night).
Real requirement lines from that night's ITEMS.json / pool. Run from the repo
root: python3 -m pytest tests/test_gap_audit_0929.py -q"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_rank_fixes import _import_js_graph  # noqa: E402

J = _import_js_graph()


class TestYoeShapes(unittest.TestCase):
    def test_label_form(self):   # Firecrawl Agent Experience / Open Source Eng
        t = ("On-site, five days a week. Job Type: Full-Time Experience: 5+ years "
             "Work Authorization: Must be authorized to work in the United States")
        self.assertEqual(J._required_yoe(t)[0], 5)

    def test_years_as_a_role(self):   # Anthropic Beneficial Deployments
        t = ("You Might Be a Good Fit If You Have: 4+ years as a Software Engineer, "
             "Forward Deployed Engineer, or technical founder - with production experience.")
        self.assertEqual(J._required_yoe(t)[0], 4)

    def test_company_prose_still_ignored(self):
        t = "For 10 years, Scale has provided the high-quality data."
        self.assertEqual(J._required_yoe(t)[0], 0)


class TestPhdClamp(unittest.TestCase):
    def _phd(self, t):
        return "PhD required" in J._hard_constraints(t, "")[1]

    def test_curly_apostrophe(self):   # Cerebras Kernel Engineer - New Grad
        self.assertFalse(self._phd("Minimum Skills & Qualifications Bachelor’s, "
                                   "Master’s, or PhD in Computer Science."))

    def test_slash_list(self):   # Mirage RE Agentic Systems
        self.assertFalse(self._phd("What makes you a great fit BS/MS/PhD in CS, ML, "
                                   "or related field Strong track record."))

    def test_preferred_heading(self):   # Thinking Machines research roles
        self.assertFalse(self._phd(
            "Preferred qualifications (we encourage you to apply if you meet some "
            "but not all of these): Experience with RL. PhD in Computer Science, "
            "Machine Learning, Physics, Mathematics, or a related discipline."))

    def test_credential_negation(self):   # Cognition RE Mid-Training
        self.assertFalse(self._phd("We care more about demonstrated capability than "
                                   "credentials. A PhD is one signal among many."))

    def test_student_list(self):   # Jane Street ML Researcher
        self.assertFalse(self._phd("You should be: An undergraduate, PhD student, or "
                                   "postdoc with practical experience."))

    def test_real_requirement_still_clamps(self):   # Anthropic RS Life Sciences
        self.assertTrue(self._phd("Minimum qualifications Have a Ph.D. in a biological "
                                  "science (molecular biology, biochemistry)."))


class TestGradWindow(unittest.TestCase):
    def test_window_after_may_2026(self):   # Scale AI Public Sector New Grad
        m, r = J._hard_constraints("Requirements A graduation date in Fall 2026 or "
                                   "Spring 2027 with a Bachelor's degree.", "")
        self.assertLess(m, 0.5)
        self.assertTrue(any("graduation window" in x for x in r))

    def test_window_including_spring_2026_passes(self):
        m, r = J._hard_constraints("A graduation date between Spring 2026 and "
                                   "Spring 2027.", "")
        self.assertFalse(any("graduation window" in x for x in r))


class TestBodySeniority(unittest.TestCase):
    def _gate(self, text):
        p = {"title": "Member of Technical Staff, Agentic Release Engineer",
             "org_key": "vapi", "extra": {"location": "San Francisco"},
             "source": "ats_jobs"}
        return J._posting_gate(p, text, J._load_target_boards(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target_boards.json")))

    def test_we_need_senior_staff(self):   # Vapi
        g = self._gate("We need a senior/staff engineer to remove bottlenecks.")
        self.assertEqual(g["reason"], "seniority-body")

    def test_working_with_seniors_is_fine(self):
        g = self._gate("You will work alongside senior engineers and learn fast.")
        self.assertNotEqual(g["reason"], "seniority-body")


if __name__ == "__main__":
    unittest.main()
