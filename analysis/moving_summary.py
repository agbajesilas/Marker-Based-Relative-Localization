"""Summarize the moving-box sequence: pose-output rate, detection gaps, depth availability,
and a trajectory figure for the report and slides.

Run estimate_distance.py on the moving recording first, e.g.
  python3 src/estimate_distance.py moving.r3d --marker-mm 150 --marker-w-mm 150.9 --min-conf 1 --video \
        --out results/moving/run
then
  python3 analysis/moving_summary.py results/moving/main/frames.csv

There is no frame-wise ground truth for the moving box, so nothing here is an accuracy number.
|z_RGB - z_D| is reported only as agreement between the two sensors.
"""
import argparse
import csv
import os

import numpy as np


def num(v):
    return float(v) if v not in ("", None) else np.nan


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    t = np.array([num(r["time_s"]) for r in rows])
    det = np.array([int(r["detected"]) for r in rows], bool)
    g = lambda k: np.array([num(r.get(k, "")) for r in rows])
    return t, det, g("z_rgb"), g("z_d"), g("z_f"), g("tx"), g("view_angle_deg")


def gaps(det):
    """Runs of consecutive undetected frames, as (start index, length)."""
    out, start = [], None
    for i, d in enumerate(det):
        if not d and start is None:
            start = i
        if d and start is not None:
            out.append((start, i - start))
            start = None
    if start is not None:
        out.append((start, len(det) - start))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_csv")
    ap.add_argument("--tex", default="results/report_numbers/numbers_moving.tex", help="LaTeX macros file to write")
    ap.add_argument("--fig", default="results/figures/moving_traj.pdf", help="trajectory figure to write (.pdf or .png)")
    args = ap.parse_args()

    t, det, zr, zd, zf, tx, ang = load(args.frames_csv)
    n = len(t)
    dt = np.median(np.diff(t)) if n > 1 else 1 / 60
    fps = 1.0 / dt
    duration = n * dt
    g = gaps(det)
    longest = max((L for _, L in g), default=0)
    has_d = np.isfinite(zd)
    matched = det & has_d
    agree = np.abs(zr[matched] - zd[matched]) * 100 if matched.any() else np.array([])

    s = {
        "MovFrames": f"{n:,}".replace(",", "{,}"),
        "MovDuration": f"{duration:.1f}",
        "MovFps": f"{fps:.0f}",
        "MovDetRate": f"{100 * det.mean():.1f}",
        "MovPoseRate": f"{det.sum() / duration:.1f}",
        "MovGaps": f"{len(g)}",
        "MovLongestGapFrames": f"{longest}",
        "MovLongestGapMs": f"{1000 * longest * dt:.0f}",
        "MovDepthAvail": f"{100 * has_d.mean():.1f}",
        "MovZmin": f"{np.nanmin(zr):.2f}" if det.any() else "--",
        "MovZmax": f"{np.nanmax(zr):.2f}" if det.any() else "--",
        "MovAgreeMed": f"{np.median(agree):.1f}" if agree.size else "--",
        "MovRuntimeMs": "",
    }
    s.pop("MovRuntimeMs")

    print(f"frames {n}, {duration:.1f} s at {fps:.0f} fps")
    print(f"detected {det.sum()} ({s['MovDetRate']}%), pose output {s['MovPoseRate']} Hz")
    print(f"gaps {len(g)}, longest {longest} frames ({s['MovLongestGapMs']} ms)")
    print(f"z_D available in {s['MovDepthAvail']}% of frames; z_RGB range {s['MovZmin']}-{s['MovZmax']} m")
    print(f"median |z_RGB - z_D| on matched frames: {s['MovAgreeMed']} cm (agreement, not accuracy)")

    with open(args.tex, "w") as f:
        f.write("% written by moving_summary.py from " + os.path.basename(args.frames_csv) + "\n")
        for k, v in s.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("wrote", args.tex)

    # ---------- figure: distance over time (top) and top-view path (bottom)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    C_RGB, C_D, C_F = "#E69F00", "#009E73", "#0b3d91"   # Okabe-Ito orange / bluish green, dark blue: high contrast, colour-blind safe
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.3, 3.4), gridspec_kw={"height_ratios": [1.15, 1]})
    a1.plot(t, zr, color=C_RGB, lw=2.6, label=r"$z_{\mathrm{RGB}}$", zorder=2)
    a1.plot(t, zd, ".", color=C_D, ms=3.0, label=r"$z_D$", zorder=4)
    a1.plot(t, zf, color=C_F, lw=0.9, label=r"$z_F$", zorder=3)
    for s0, L in g:  # shade detection gaps
        a1.axvspan(t[s0] - dt / 2, t[min(s0 + L, n) - 1] + dt / 2, color="#7f7f7f", alpha=0.25, lw=0, zorder=1)
    a1.set_xlabel("time (s)")
    a1.set_ylabel("forward distance (m)")
    a1.legend(frameon=False, ncol=3, loc="upper left", fontsize=7, handlelength=1.4, markerscale=2.5)
    a1.grid(axis="y", lw=0.4, color="#e3e3e3")

    ok = det & np.isfinite(tx)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("t", ["#a9c4ee", "#0b3d91"])
    sc = a2.scatter(tx[ok], zf[ok], c=t[ok], cmap=cmap, s=4, lw=0)
    a2.plot([0], [0], marker="s", color="black", ms=4)
    a2.annotate("phone", (0, 0), xytext=(4, 2), textcoords="offset points", fontsize=7)
    a2.set_xlabel("lateral $x$ (m)")
    a2.set_ylabel("$z_F$ (m)")
    xm = max(0.5, np.nanmax(np.abs(tx[ok])) + 0.2) if ok.any() else 1.0
    a2.set_xlim(-xm, xm)
    a2.set_ylim(-0.2, np.nanmax(zf[ok]) + 0.3 if ok.any() else 4.5)
    a2.grid(lw=0.4, color="#e3e3e3")
    cb = fig.colorbar(sc, ax=a2, pad=0.02, fraction=0.05)
    cb.set_label("time (s)", fontsize=7)
    cb.ax.tick_params(labelsize=6, width=0.5)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    fig.savefig(args.fig, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", args.fig)


if __name__ == "__main__":
    main()
