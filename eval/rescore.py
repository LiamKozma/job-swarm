#!/usr/bin/env python3
"""Recompute metrics from saved per-doc scores (results/embed_<variant>.json)
with the CURRENT grades (inputs/grades.json, inputs/bg_grades.json) - no GPU.
Use after adding hand grades, or to compare variants side by side.
  python3 rescore.py [--results DIR] [VARIANT ...]     (default: every embed_*.json)
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="*")
ap.add_argument("--results", default=common.RESULTS)
ap.add_argument("--dataset", default=None)
ap.add_argument("--tsv", default=None, help="write a comparison TSV here")
ap.add_argument("--vs", default=None, help="paired bootstrap of every variant against this one (e.g. V0)")
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
rows = common.load_dataset(a.dataset)
files = [os.path.join(a.results, f"embed_{v}.json") for v in a.variants] or \
    sorted(glob.glob(os.path.join(a.results, "embed_*.json")))
out = []
for fp in files:
    r = json.load(open(fp))
    m = common.score_all(rows, r["scores"])
    print("\n".join(common.summary_lines(r["variant"], r.get("desc"), m)))
    out.append(common.leaderboard_row("rescore", r["variant"], m, r.get("spec", {})))
    if a.vs and r["variant"] != a.vs:
        base = json.load(open(os.path.join(a.results, f"embed_{a.vs}.json")))["scores"]
        bt = common.paired_bootstrap(rows, base, r["scores"], n=a.boot)
        print(f"  vs {a.vs} ({common.PRIMARY_POOL}, paired bootstrap n={a.boot}): " + "  ".join(
            f"d{k} {v['mean']:+.3f} CI90 [{v['ci90'][0]:+.3f},{v['ci90'][1]:+.3f}] P(better) {v['p_b_better']:.2f}"
            for k, v in bt.items()))
if a.tsv:
    with open(a.tsv, "w") as f:
        f.write(common.LB_HEADER)
        f.writelines(out)
