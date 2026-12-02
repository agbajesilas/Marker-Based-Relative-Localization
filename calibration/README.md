# Calibration

A cross-check of ARKit's intrinsics, using a ChArUco board shown on a flat monitor.

**Board:** 7 × 5, DICT_5X5_100, squares 61.6 mm and markers 45.8 mm, measured on the screen.
A monitor was used because the printed board came out too small and slightly stretched (by 1.0103).

**Recording:** `2026-11-28--00-21-32.r3d`, with focus locked. The recording is not included in the
dataset download; the cached detections below let you refit without it.

**Fit:** 150 views, full OpenCV model, RMS 0.15 px.

| | fx | fy | cx | cy |
|---|---|---|---|---|
| ARKit (same recording) | 681.6 | 681.6 | 362.4 | 483.9 |
| ChArUco calibration | 686.8 | 686.5 | 356.0 | 484.1 |

Distortion D = [k1, k2, p1, p2, k3] = [0.2581, −0.8993, −0.0003, −0.0004, 0.9396].

## Files

| File | What it is |
|---|---|
| `dump.py` | Detects ChArUco corners in a recording: `python3 calibration/dump.py <rec.r3d> 3 detections.pkl 0.0616 0.0458` |
| `detections_2026-11-28--00-21-32.pkl` | Cached detections (3,209 views), so the fit can be rerun without the recording |
| `make_calibration_json.py` | Fits the model to 150 evenly spread views and writes `calibration_screen.json` |
| `calibration_screen.json` | Configuration B: ARKit per-frame K scaled by the calibrated/ARKit focal ratio (1.0076, 1.0071), with the calibrated principal point and distortion |
| `calibration_screen_distortion_only.json` | Configuration A: ARKit per-frame K unchanged, plus the calibrated distortion |
| `calibration_screen_ratio_only.json` | Variant: focal ratio only, no distortion |
| `calibration_screen_k1k2.json` | Variant: model with k1 and k2 only |
| `exploratory/` | Earlier attempts (printed boards, checkerboard, per-frame focal fits). Kept as they were used; they expect their inputs in the working directory and are not maintained |

`estimate_distance.py --calib <json>` applies a file. The `arkit_ratio` mode keeps ARKit's per-frame
K, because it follows autofocus during the experiment, and corrects it rather than replacing it.

Re-running `make_calibration_json.py` reproduces the stored values to about 1e-10, the
optimiser's round-off.
