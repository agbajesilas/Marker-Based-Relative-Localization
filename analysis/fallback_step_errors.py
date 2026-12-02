"""Step error of the fused estimator AS DEPLOYED (with RGB fallback), from existing results.

No re-processing of recordings is needed: it only reads the summary.csv files that
estimate_distance.py already wrote.

The tables in the report use matched frames only, so z_F is only scored where depth exists.
In real use z_F falls back to z_RGB whenever depth is missing. This script scores that
behaviour on ALL steps, using the all-frame medians already stored in summary.csv:
  z_rgb_med : median z_RGB over all detected frames
  z_f_med   : median z_F over all detected frames (= z_RGB on frames without valid depth)

Usage
  python3 analysis/fallback_step_errors.py results/stationary/main_high/summary.csv \
         results/stationary/main_medium/summary.csv --tex results/report_numbers/numbers_fallback.tex
  (first file = high-confidence run, second = medium-confidence run)
"""
import csv
import sys
from collections import defaultdict

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for c in ("angle", "run", "tape_m", "z_rgb_med", "z_f_med"):
        if c not in rows[0]:
            sys.exit(f"{path}: column '{c}' not found (columns: {list(rows[0])})")
    return rows


def steps(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["tape_m"] and r["z_rgb_med"] and r["z_f_med"]:
            groups[(int(float(r["angle"])), int(float(r["run"])))].append(r)
    out = []
    for (a, k), g in sorted(groups.items()):
        g.sort(key=lambda r: float(r["tape_m"]))
        for s0, s1 in zip(g, g[1:]):
            dd = float(s1["tape_m"]) - float(s0["tape_m"])
            label = f"{round(float(s0['tape_m']))}->{round(float(s1['tape_m']))} m"
            e = {m: (float(s1[f"{m}_med"]) - float(s0[f"{m}_med"])) - dd for m in ("z_rgb", "z_f")}
            out.append((label, e))
    return out


def mae(st, method, label="all"):
    sel = [e for l, e in st if label == "all" or l == label]
    return 100 * np.mean([abs(e[method]) for e in sel]), len(sel)


def report(path):
    st = steps(load(path))
    print(f"\n{path}   (mean |step error|, cm, all frames, z_F with RGB fallback)")
    print(f"  {'interval':10s} {'n':>3s} {'z_RGB':>7s} {'z_F':>7s}")
    for lab in sorted({s[0] for s in st}) + ["all"]:
        sel = [e for l, e in st if lab == "all" or l == lab]
        r = 100 * np.mean([abs(e["z_rgb"]) for e in sel])
        f = 100 * np.mean([abs(e["z_f"]) for e in sel])
        print(f"  {lab:10s} {len(sel):3d} {r:7.2f} {f:7.2f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summaries", nargs="+", help="summary.csv files: high-confidence first, then medium")
    ap.add_argument("--tex", default="", help="write LaTeX macros for the report")
    a = ap.parse_args()
    for p in a.summaries:
        report(p)
    if a.tex:
        names = ["High", "Med"]
        with open(a.tex, "w") as f:
            f.write("% written by fallback_step_errors.py\n")
            st0 = steps(load(a.summaries[0]))
            r, n = mae(st0, "z_rgb")
            f.write(f"\\newcommand{{\\FbRGB}}{{{r:.2f}}}\n\\newcommand{{\\FbN}}{{{n}}}\n")
            for name, p in zip(names, a.summaries):
                st = steps(load(p))
                f.write(f"\\newcommand{{\\Fb{name}}}{{{mae(st, 'z_f')[0]:.2f}}}\n")
                f.write(f"\\newcommand{{\\Fb{name}Far}}{{{mae(st, 'z_f', '3->4 m')[0]:.2f}}}\n")
        print("wrote", a.tex)
