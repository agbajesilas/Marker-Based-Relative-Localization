"""Table 5: Original / Experiment A / Experiment B on the same 60 recordings (marker-corrected, medium confidence).
Original = ARKit per-frame K, D = 0.   A = ARKit per-frame K, calibrated D.   B = recalibrated K, calibrated D.
Run from the repository root:  python3 analysis/calib_compare.py   -> results/report_numbers/numbers_calib.tex
Step errors use all-frame medians on all 45 steps (z_F with RGB fallback), as in fallback_step_errors.py."""
import csv, json, sys
import numpy as np
sys.path.insert(0, "analysis")
from fallback_step_errors import load, steps, mae

cfg = [("Orig", "main_medium", None),
       ("A", "calib_A_medium", "calibration/calibration_screen_distortion_only.json"),
       ("B", "calib_B_medium", "calibration/calibration_screen.json")]
c = json.load(open("calibration/calibration_screen.json"))
M = {"CalViews": str(c["n_views"]), "CalRMS": f"{c['rms_px']:.2f}", "CalFx": f"{c['K'][0][0]:.1f}", "CalFy": f"{c['K'][1][1]:.1f}",
     "CalCx": f"{c['K'][0][2]:.1f}", "CalCy": f"{c['K'][1][2]:.1f}", "CalFxArkit": f"{c['arkit_fx_mean']:.1f}",
     "CalRatio": f"{100*(c['ratio_fx']-1):+.1f}", "CalSubsetSd": f"{100*c['fx_subset_sd_px']/c['K'][0][0]:.1f}"}
k = c["dist_k1k2p1p2k3"]
M.update(CalKone=f"{k[0]:+.3f}", CalKtwo=f"{k[1]:+.3f}", CalKthree=f"{k[4]:+.3f}", CalPone=f"{k[2]:+.4f}", CalPtwo=f"{k[3]:+.4f}")
for tag, run, _ in cfg:
    rows = list(csv.DictReader(open(f"results/stationary/{run}/summary.csv")))
    st = steps(load(f"results/stationary/{run}/summary.csv"))
    r, n = mae(st, "z_rgb"); rf, _ = mae(st, "z_rgb", "3->4 m"); fz, _ = mae(st, "z_f")
    bias = {d: 100 * np.mean([float(x["z_rgb_med"]) - float(x["tape_m"]) for x in rows if round(float(x["tape_m"])) == d]) for d in (1, 2, 3, 4)}
    M.update({f"Cal{tag}RGB": f"{r:.2f}", f"Cal{tag}RGBFar": f"{rf:.2f}", f"Cal{tag}F": f"{fz:.2f}",
              f"Cal{tag}BiasOne": f"{bias[1]:+.1f}", f"Cal{tag}BiasThree": f"{bias[3]:+.1f}", f"Cal{tag}BiasFour": f"{bias[4]:+.1f}"})
    print(f"{tag:5s} RGB all45 {r:.2f}  3->4 {rf:.2f}  z_F fallback {fz:.2f}  bias 1/2/3/4 m " + " ".join(f"{bias[d]:+.1f}" for d in (1, 2, 3, 4)))
with open("results/report_numbers/numbers_calib.tex", "w") as fh:
    fh.write("% written by analysis/calib_compare.py\n")
    for a, b in M.items():
        fh.write(f"\\newcommand{{\\{a}}}{{{b}}}\n")
print("wrote results/report_numbers/numbers_calib.tex")
