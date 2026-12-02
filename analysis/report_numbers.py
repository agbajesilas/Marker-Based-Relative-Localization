"""Every number quoted in the final report, computed from the result folders.

Run from the repository root:   python3 analysis/report_numbers.py
Prints the numbers (with the report section they belong to) and writes
results/report_numbers/numbers_main.tex with LaTeX macros for the main-text values.
Main results = marker-corrected runs with ARKit intrinsics (results/stationary/main_high, main_medium).
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np


def summary(run):
    rows = list(csv.DictReader(open(f"results/stationary/{run}/summary.csv")))
    for r in rows:
        r["angle"], r["run"], r["d"] = int(r["angle"]), int(r["run"]), round(float(r["tape_m"]))
    return rows


def f(v):
    return None if v in ("", None) else float(v)


def steps(rows, key="_med_matched"):
    """Eq. (1) step errors (cm) per (angle, run, interval); None where a method has no value."""
    g = {(r["angle"], r["run"], r["d"]): r for r in rows}
    out = []
    for a in (0, 30, 45):
        for k in range(1, 6):
            for d in (1, 2, 3):
                s0, s1 = g[(a, k, d)], g[(a, k, d + 1)]
                dd = float(s1["tape_m"]) - float(s0["tape_m"])
                e = {}
                for m in ("z_rgb", "z_d", "z_f"):
                    z0, z1 = f(s0[m + key]), f(s1[m + key])
                    e[m] = None if z0 is None or z1 is None else 100 * ((z1 - z0) - dd)
                out.append(dict(angle=a, run=k, frm=d, **e))
    return out


def mae(st, m, sel=lambda s: True, matched=True):
    v = [abs(s[m]) for s in st if sel(s) and s[m] is not None and (not matched or s["z_d"] is not None)]
    return (float(np.mean(v)) if v else float("nan")), len(v)


def avail(rows, sel=lambda r: True):
    """Mean over recordings of the share of all frames with a valid z_D (as in the draft)."""
    return 100 * float(np.mean([float(r["fused_availability"]) for r in rows if sel(r)]))


def main():
    M = {}
    hi, me = summary("main_high"), summary("main_medium")
    st_hi, st_me = steps(hi), steps(me)

    print("== Table 3 / abstract (matched frames, mean |step error| cm)")
    for lab, st in (("high", st_hi), ("medium", st_me)):
        for iv in (1, 2, 3, None):
            sel = (lambda s, iv=iv: iv is None or s["frm"] == iv)
            vals = [mae(st, m, sel) for m in ("z_rgb", "z_d", "z_f")]
            n = vals[0][1]
            name = "all" if iv is None else f"{iv}->{iv+1}"
            if n:
                print(f"  {lab:6s} {name:5s} n={n:2d}  " + "  ".join(f"{m} {v:.2f}" for m, (v, _) in zip(("rgb", "d", "f"), vals)))
    for tag, st in (("High", st_hi), ("Med", st_me)):
        for m, short in (("z_rgb", "R"), ("z_d", "D"), ("z_f", "F")):
            M[f"St{tag}{short}"] = f"{mae(st, m)[0]:.2f}"
        M[f"St{tag}N"] = str(mae(st, "z_rgb")[1])
    for iv, nm in ((1, "One"), (2, "Two")):
        for m, short in (("z_rgb", "R"), ("z_d", "D"), ("z_f", "F")):
            M[f"StHigh{nm}{short}"] = f"{mae(st_hi, m, lambda s, iv=iv: s['frm'] == iv)[0]:.2f}"
        M[f"StHigh{nm}N"] = str(mae(st_hi, "z_rgb", lambda s, iv=iv: s["frm"] == iv)[1])
    for m, short in (("z_rgb", "R"), ("z_d", "D"), ("z_f", "F")):
        M[f"StMedFar{short}"] = f"{mae(st_me, m, lambda s: s['frm'] == 3)[0]:.1f}"

    print("== Why fusion helps (medium, matched)")
    ms = [s for s in st_me if s["z_d"] is not None]
    opp = sum(np.sign(s["z_rgb"]) != np.sign(s["z_d"]) for s in ms)
    opp_far = sum(np.sign(s["z_rgb"]) != np.sign(s["z_d"]) for s in ms if s["frm"] == 3)
    n_far = sum(1 for s in ms if s["frm"] == 3)
    beat_r = sum(abs(s["z_f"]) < abs(s["z_rgb"]) for s in ms)
    beat_d = sum(abs(s["z_f"]) < abs(s["z_d"]) for s in ms)
    print(f"  opposite signs {opp}/{len(ms)} (3->4: {opp_far}/{n_far}); fusion beats RGB {beat_r}, depth {beat_d}")
    M.update(SignOpp=str(opp), SignOppFar=str(opp_far), SignNFar=str(n_far), BeatRGB=str(beat_r), BeatD=str(beat_d))

    print("== Effect of angle and run (medium, matched)")
    for a in (0, 30, 45):
        v = [mae(st_me, m, lambda s, a=a: s["angle"] == a)[0] for m in ("z_rgb", "z_d", "z_f")]
        print(f"  angle {a:2d}: rgb {v[0]:.1f} d {v[1]:.1f} f {v[2]:.1f}")
        for m, short, x in zip(("z_rgb", "z_d", "z_f"), "RDF", v):
            M[f"Ang{a}{short}"] = f"{x:.1f}"
    runs = [mae(st_me, "z_f", lambda s, k=k: s["run"] == k)[0] for k in range(1, 6)]
    best = [all(mae(st_me, "z_f", lambda s, k=k: s["run"] == k)[0] <= mae(st_me, m, lambda s, k=k: s["run"] == k)[0]
                for m in ("z_rgb", "z_d")) for k in range(1, 6)]
    print(f"  fused by run: {[round(x, 2) for x in runs]}, fusion best in {sum(best)} of 5 runs")
    M.update(RunFMin=f"{min(runs):.1f}", RunFMax=f"{max(runs):.1f}", RunFBest=str(sum(best)))

    print("== Table 4: per-station medians (mean over 5 runs); z_D medium-confidence; dagger = no high-conf depth")
    hi_ok = {(r["angle"], r["d"]) for r in hi if f(r["z_d_med"]) is not None}
    for a in (0, 30, 45):
        for d in (1, 2, 3, 4):
            R = [r for r in me if r["angle"] == a and r["d"] == d]
            det = 100 * np.mean([float(r["detection_rate"]) for r in R])
            zr = np.mean([float(r["z_rgb_med"]) for r in R])
            zd = [f(r["z_d_med"]) for r in R if f(r["z_d_med"]) is not None]
            zdv = np.mean(zd) if zd else float("nan")
            va = np.mean([float(r["view_angle_med"]) for r in R])
            dag = "" if (a, d) in hi_ok else "†"
            print(f"  {a:2d} {d} det {det:5.1f} zr {zr:.3f} zd {zdv:.3f}{dag} view {va:.1f}")
            M[f"Tab{a}d{d}"] = f"{det:.1f}".replace(".0", "") if det < 100 else "100"
            M[f"Tab{a}d{d}R"] = f"{zr:.3f}"
            M[f"Tab{a}d{d}D"] = f"{zdv:.3f}" + (r"$^\dagger$" if dag else "")
            M[f"Tab{a}d{d}V"] = f"{va:.1f}"
    b4r = [np.mean([float(r["z_rgb_med"]) for r in me if r["angle"] == a and r["d"] == 4]) - 4 for a in (0, 30, 45)]
    b4d = [np.mean([f(r["z_d_med"]) for r in me if r["angle"] == a and r["d"] == 4 and f(r["z_d_med"]) is not None]) - 4 for a in (0, 30, 45)]
    print(f"  4 m: z_RGB - tape by angle {[round(100*x,1) for x in b4r]} cm; z_D - tape {[round(100*x,1) for x in b4d]} cm")
    M.update(BiasRMin=f"{-100*max(b4r):.0f}", BiasRMax=f"{-100*min(b4r):.0f}",
             BiasDMin=f"{100*min(b4d):.0f}", BiasDMax=f"{100*max(b4d):.0f}")

    print("== Table 6 sensitivity (avail = mean per-recording %, matched-step MAE cm)")
    for run, c, sg in (("sens_high_s0.3", "High", "0.3"), ("main_high", "High", "0.5"), ("sens_high_s0.8", "High", "0.8"),
                       ("sens_medium_s0.3", "Medium", "0.3"), ("main_medium", "Medium", "0.5"),
                       ("sens_medium_s0.8", "Medium", "0.8"), ("sens_noconf", "None", "0.5")):
        rows = summary(run); st = steps(rows)
        v = [mae(st, m)[0] for m in ("z_rgb", "z_d", "z_f")]
        n = mae(st, "z_rgb")[1]
        print(f"  {c:6s} {sg} avail {avail(rows):5.1f} n {n:2d}  rgb {v[0]:.2f} d {v[1]:.2f} f {v[2]:.2f}")
        k = f"Sens{c}{sg.replace('.', '')}"
        M.update({k + "A": f"{avail(rows):.1f}", k + "N": str(n), k + "R": f"{v[0]:.2f}", k + "D": f"{v[1]:.2f}", k + "F": f"{v[2]:.2f}"})

    print("== Detection, orientation")
    n = sum(int(r["n_frames"]) for r in me); nd = sum(int(r["n_detected"]) for r in me)
    print(f"  detected {nd}/{n} = {100*nd/n:.1f}%")
    for a in (0, 30, 45):
        va = [float(r["view_angle_med"]) for r in me if r["angle"] == a and r["d"] < 4]
        print(f"  view angle 1-3 m, {a} deg placement: median {np.median(va):.1f} (range of station means "
              f"{min(np.mean([float(r['view_angle_med']) for r in me if r['angle']==a and r['d']==d]) for d in (1,2,3)):.1f}-"
              f"{max(np.mean([float(r['view_angle_med']) for r in me if r['angle']==a and r['d']==d]) for d in (1,2,3)):.1f})")
    rp = []
    for r in me:
        for fr in csv.DictReader(open(f"results/stationary/main_medium/{r['recording']}/frames.csv")):
            if fr["reproj_px"]:
                rp.append(float(fr["reproj_px"]))
    print(f"  reprojection error: mean {np.mean(rp):.3f} px, median {np.median(rp):.3f} px")
    M["ReprojMean"] = f"{np.mean(rp):.2f}"

    os.makedirs("results/report_numbers", exist_ok=True)
    with open("results/report_numbers/numbers_main.tex", "w") as fh:
        fh.write("% written by analysis/report_numbers.py from results/stationary/main_* (ARKit K, marker 150.9 x 150.0 mm)\n")
        for k, v in M.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("wrote results/report_numbers/numbers_main.tex with", len(M), "macros")


if __name__ == "__main__":
    main()
