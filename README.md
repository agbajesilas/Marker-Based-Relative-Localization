# RGB and LiDAR-Assisted Relative Localization of a Marked Object

Computer vision class project, University of Texas at Arlington. Silas Agbaje, Bhumika Pandey.

A fixed iPhone watches a box carrying a 15 cm ArUco marker. We estimate the box's forward
distance from the phone in two ways and compare them with a tape measure:

- **RGB:** detect the marker, solve its pose with PnP, take z_RGB = t_z.
- **LiDAR depth:** take the median ARKit depth inside the marker, keeping only confident pixels (z_D).
- **Fused:** z_F = (z_RGB + z_D) / 2 when depth is valid, otherwise z_RGB.

The question: does the iPhone's LiDAR make marker-based distance estimates more accurate, and
how does that change with distance and viewing angle?

## Key results

60 stationary recordings (4 distances × 3 yaw angles × 5 runs, 18,230 frames). The score is the
error of each 1 m step between stations, so the unknown offset between the tape and the lens cancels.

| Confidence kept | Steps | RGB | Depth | Fused |
|---|---|---|---|---|
| medium + high | 43 | 3.68 | 5.65 | **1.86** |
| high only | 25 | 2.35 | 2.89 | **1.74** |

Mean absolute step error in cm, on steps where both sensors have a value.

- RGB and depth errors point in opposite directions in 30 of 43 steps, so averaging cancels much of the error.
- Confident depth fades with range: high-confidence depth is available in 100% of frames at 1 m and 0% at 4 m.
- With the ARKit intrinsics, our own ChArUco calibration agrees on focal length to within 0.8%.
  Adding the calibrated lens distortion lowers the RGB step error from 4.1 to 2.5 cm (all 45 steps).
- Moving box (83 s): pose in 99.8% of frames (59.8 Hz), longest gap 33 ms. ARKit rates
  the moving box as low confidence beyond about 1 m, so depth is available in only 12.7% of frames.

Full write-up: [`report/report.pdf`](report/report.pdf). What changed from the draft, and why:
[`docs/CORRECTIONS.md`](docs/CORRECTIONS.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Pipeline. `estimate_distance.py` (RGB, depth, fusion, per-frame logs, figures, overlay video), `r3d_io.py` (Record3D `.r3d` reader), `calibrate_charuco.py`, `make_targets.py` |
| `analysis/` | Turns results into the report's numbers and figures |
| `calibration/` | Screen ChArUco calibration: cached detections, fitted JSONs, scripts. `exploratory/` holds earlier attempts, kept as used |
| `targets/` | Printable ArUco marker (DICT_4X4_50, ID 0, 150 mm) and calibration boards |
| `results/` | Per-frame and per-recording outputs of every run in the report, plus the report's figures (`figures/`) and the numbers it quotes (`report_numbers/`); see [`results/README.md`](results/README.md) |
| `report/` | The final report (PDF) |
| `slides/` | Presentation |
| `data/` | Where the raw recordings go (see [`data/README.md`](data/README.md); they are attached to the `data-v1` release) |
| `logs/` | Console output of each run |

## Setup

Python 3.10. The results were produced with OpenCV 5.0.0, NumPy 1.26.4, SciPy 1.15.3 and
Matplotlib 3.10.

```
pip install -r requirements.txt
```

## Reproduce

Run everything from the repository root.

**Numbers and figures from the stored results.** No raw data is needed. Outputs go to
`results/report_numbers/` (one LaTeX macro per number quoted in the report) and `results/figures/`:

```
python3 analysis/report_numbers.py        # Tables 3, 4, 6 and text
python3 analysis/calib_compare.py         # Table 5 (Original / A / B)
python3 analysis/fallback_step_errors.py results/stationary/main_high/summary.csv \
        results/stationary/main_medium/summary.csv --tex results/report_numbers/numbers_fallback.tex
python3 analysis/make_figures.py          # Figures 3-5
python3 analysis/moving_summary.py results/moving/main/frames.csv    # moving numbers + Figure 6
```

**Results from the raw recordings.** Download the data first (see `data/README.md`):

```
D=$(ls data/stationary/*/a*_r*_d*.r3d | sort)
python3 src/estimate_distance.py $D --marker-mm 150 --marker-w-mm 150.9 --min-conf 1 --figs 0 \
        --out results/stationary/main_medium
```

[`results/README.md`](results/README.md) lists the exact command behind every results folder.

## Notes

- The printed marker measures 150.9 mm wide and 150.0 mm tall, so the pipeline models it as a rectangle (`--marker-w-mm`).
- Intrinsics come from ARKit for every frame (they follow autofocus). `--calib` adds a calibration on top; see `calibration/README.md`.
- Processing is offline, on recordings. Detection and PnP take about 2.9 ms per frame on a laptop; this is not live on-phone latency.

## License

Code: MIT (see [`LICENSE`](LICENSE)). Report, figures and data: CC BY 4.0.
