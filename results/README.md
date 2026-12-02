# Results

Every folder was written by `src/estimate_distance.py`. Run from the repository root with:

```
D=$(ls data/stationary/*/a*_r*_d*.r3d | sort)
M="--marker-mm 150 --marker-w-mm 150.9 --figs 0"
```

## Stationary experiment (`stationary/`)

| Folder | Used for | Command |
|---|---|---|
| `main_high` | Tables 3, 4, 6; Figures 3–5 | `$D $M --min-conf 2 --out results/stationary/main_high` |
| `main_medium` | Main results; "Original" column of Table 5 | `$D $M --min-conf 1 --out results/stationary/main_medium` |
| `calib_A_medium` | Table 5, configuration A: ARKit K + calibrated distortion | `$D $M --min-conf 1 --calib calibration/calibration_screen_distortion_only.json --out ...` |
| `calib_B_medium` | Table 5, configuration B: recalibrated K + distortion | `$D $M --min-conf 1 --calib calibration/calibration_screen.json --out ...` |
| `calib_ratio_only_medium` | Calibration variant: focal ratio only, no distortion | `$D $M --min-conf 1 --calib calibration/calibration_screen_ratio_only.json --out ...` |
| `calib_k1k2_medium` | Calibration variant: D = [k1, k2, 0, 0, 0] | `$D $M --min-conf 1 --calib calibration/calibration_screen_k1k2.json --out ...` |
| `sens_high_s0.3`, `sens_high_s0.8` | Table 6 (region size σ) | `$D $M --min-conf 2 --shrink 0.3` (or `0.8`) |
| `sens_medium_s0.3`, `sens_medium_s0.8` | Table 6 | `$D $M --min-conf 1 --shrink 0.3` (or `0.8`) |
| `sens_noconf` | Table 6, confidence ignored | `$D $M --ignore-conf` |
| `uncorrected_high`, `uncorrected_medium` | Before the marker correction (square 150 mm marker); see `docs/CORRECTIONS.md` | `$D --marker-mm 150 --figs 0 --min-conf 2` (or `1`) |

`numbers_fallback_baseline.tex` holds the fallback step errors of the uncorrected runs.

Each folder contains:
- `summary.csv`: one row per recording, with the detection rate, depth availability and medians of z_RGB, z_D and z_F (over all frames and over matched frames);
- `step_errors.csv`: Eq. (1) step errors;
- one subfolder per recording, with `frames.csv` (per-frame z_RGB, z_D, z_F, view angle,
  reprojection error, marker side in px, depth pixels and timing) and `summary.json`.

## Moving sequence (`moving/`)

The raw recording is not published (see `data/README.md`); these are its stored results.

| Folder | Command |
|---|---|
| `main` | `2026-11-28--13-46-46.r3d --marker-mm 150 --marker-w-mm 150.9 --min-conf 1 --video --figs 3` |
| `noconf` | same recording, `--ignore-conf --figs 0` (backs the depth-agreement sentence for 1–3 m) |

`moving/main/fig_frame02497.png` is one example frame (RGB, zoomed marker, depth, confidence).
The overlay video from `--video` is not included either (`.gitignore` excludes `*.mp4`).

## Report numbers and figures

| Folder | Written by | Contents |
|---|---|---|
| `report_numbers/` | `analysis/report_numbers.py`, `calib_compare.py`, `fallback_step_errors.py`, `moving_summary.py` | every number quoted in the report, as LaTeX macros (for example `\StMedF` = 1.86) |
| `figures/` | `analysis/make_figures.py`, `moving_summary.py` | Figures 3–6 of the report |
