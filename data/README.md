# Data

The raw recordings (about 1.4 GB) are attached to the
[`data-v1` release](https://github.com/agbajesilas/Marker-Based-Relative-Localization/releases/tag/data-v1)
of this repository, not stored in the repository itself. Licence: CC BY 4.0.

From the repository root:

```
cd data
curl -LO https://github.com/agbajesilas/Marker-Based-Relative-Localization/releases/download/data-v1/stationary.zip
curl -LO https://github.com/agbajesilas/Marker-Based-Relative-Localization/releases/download/data-v1/SHA256SUMS
unzip stationary.zip                     # -> data/stationary/100m ... 400m
sha256sum -c SHA256SUMS
```

giving

```
data/
└── stationary/
    ├── 100m/  a{angle}_r{run}_d100.r3d   (15 files)
    ├── 200m/  a{angle}_r{run}_d200.r3d
    ├── 300m/  a{angle}_r{run}_d300.r3d
    └── 400m/  a{angle}_r{run}_d400.r3d
```

## Recordings not included

- **Moving box** (`2026-11-28--13-46-46.r3d`, 83.4 s): its per-frame results are in `results/moving/`,
  so every number reported for it can be checked without the video.
- **Calibration** (`2026-11-28--00-21-32.r3d`, ChArUco board on a monitor): the cached corner
  detections are in `calibration/`, so the calibration can be refitted without the video.

Both are available on request.

## Stationary recordings

60 recordings, 18,230 frames in total, at 60 fps. The file name encodes the placement:

- `a` is the yaw of the box in degrees: 0, 30 or 45;
- `r` is the run, 1–5;
- `d` is the tape distance in cm: 100, 200, 300 or 400.

The phone is fixed. The box carries a 150.9 × 150.0 mm ArUco marker (DICT_4X4_50, ID 0).

## Format

Record3D `.r3d` exports (a zip archive):

- `metadata`: JSON, including the camera matrix `K` (column-major) and the per-frame ARKit
  intrinsics `perFrameIntrinsicCoeffs` [fx, fy, cx, cy];
- `rgbd/<i>.jpg`: 720 × 960 RGB frames;
- `rgbd/<i>.depth`: 192 × 256 float32 depth in metres, LZFSE-compressed;
- `rgbd/<i>.conf`: 192 × 256 uint8 ARKit confidence (0 low, 1 medium, 2 high), LZFSE-compressed.

The audio track Record3D adds to each export (`sound.m4a`) has been removed; nothing else is changed.
`src/r3d_io.py` reads all of these.
