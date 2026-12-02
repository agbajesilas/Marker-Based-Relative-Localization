"""Figures for the final report, from the marker-corrected results (ARKit intrinsics).

Run from the repository root:   python3 analysis/make_figures.py
Writes results/figures/step_errors.pdf, step_strip.pdf, availability.pdf.
  step_errors.pdf  mean |step error| by interval, medium+high confidence, matched frames (Table 3)
  step_strip.pdf   every signed step error, same 43 steps
  availability.pdf share of frames with a valid z_D by distance and angle, both thresholds
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_numbers import mae, steps, summary  # noqa: E402

OUT = "results/figures"
RGB, DEP, FUS = "#c9c9c1", "#8e8e85", "#2f6fd6"   # light grey, dark grey, blue (as in the draft)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
LAB = [r"$z_{RGB}$", r"$z_D$", r"$z_F$"]
METH = ("z_rgb", "z_d", "z_f")


def step_errors(st):
    fig, ax = plt.subplots(figsize=(3.3, 1.82))
    w = 0.26
    names = []
    for i, iv in enumerate((1, 2, 3)):
        sel = (lambda s, iv=iv: s["frm"] == iv)
        n = mae(st, "z_rgb", sel)[1]
        names.append(f"{iv}$\\to${iv+1} m (n={n})")
        for j, (m, col) in enumerate(zip(METH, (RGB, DEP, FUS))):
            v = mae(st, m, sel)[0]
            ax.bar(i + (j - 1) * w, v, w * 0.95, color=col, label=LAB[j] if i == 0 else None)
            ax.text(i + (j - 1) * w, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(3), names)
    ax.set_ylabel("mean |step error| (cm)")
    ax.set_ylim(0, 13.5)
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=7, handlelength=1.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/step_errors.pdf")
    plt.close(fig)


def step_strip(st):
    fig, ax = plt.subplots(figsize=(3.3, 1.82))
    rng = np.random.default_rng(0)
    ms = [s for s in st if s["z_d"] is not None]
    for i, iv in enumerate((1, 2, 3)):
        for j, (m, col) in enumerate(zip(METH, (RGB, DEP, FUS))):
            v = [s[m] for s in ms if s["frm"] == iv]
            x = i + (j - 1) * 0.25 + rng.uniform(-0.06, 0.06, len(v))
            ax.scatter(x, v, s=7, color=col, edgecolor="none", label=LAB[j] if i == 0 else None, zorder=3)
    ax.axhline(0, color="#555555", lw=0.6, zorder=1)
    ax.set_xticks(range(3), [f"{iv}$\\to${iv+1} m" for iv in (1, 2, 3)])
    ax.set_ylabel("signed step error (cm)")
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=7, handletextpad=0.2, markerscale=1.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/step_strip.pdf")
    plt.close(fig)


def availability(hi, me):
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.75), sharey=True)
    # one Okabe-Ito colour, marker and line style per angle (colour-blind safe, readable in greyscale)
    style = {0: ("#D55E00", "o", "-"), 30: ("#0072B2", "s", "--"), 45: ("#CC79A7", "^", ":")}
    for ax, rows, title in ((axs[0], hi, "high confidence"), (axs[1], me, "medium + high")):
        for a in (0, 30, 45):
            v = [100 * np.mean([float(r["fused_availability"]) for r in rows if r["angle"] == a and r["d"] == d])
                 for d in (1, 2, 3, 4)]
            col, mk, ls = style[a]
            # 0 deg drawn thicker underneath so it stays visible where it coincides with 30 deg
            ax.plot((1, 2, 3, 4), v, linestyle=ls, marker=mk, ms=5 if a == 0 else 3.5, color=col,
                    lw=2.6 if a == 0 else 1.3, zorder=2 if a == 0 else 3,
                    mfc=col, mec="white", mew=0.4, label=f"{a}$^\\circ$")
        ax.set_title(title, fontsize=8)
        ax.set_xticks((1, 2, 3, 4), ["1 m", "2 m", "3 m", "4 m"])
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
    axs[0].set_ylabel("frames with valid $z_D$ (%)")
    axs[1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/availability.pdf")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    hi, me = summary("main_high"), summary("main_medium")
    st = steps(me)
    step_errors(st)
    step_strip(st)
    availability(hi, me)
    print("wrote", ", ".join(f"{OUT}/{n}.pdf" for n in ("step_errors", "step_strip", "availability")))
