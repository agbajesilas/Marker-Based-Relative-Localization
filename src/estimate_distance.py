"""RGB vs. LiDAR forward-distance estimation of an ArUco-marked box from Record3D recordings.

For every frame:
  z_RGB : ArUco detection -> solvePnP (IPPE_SQUARE) -> t_z
  z_D   : median of valid LiDAR depth inside the (shrunken) marker region
  z_F   : (z_RGB + z_D) / 2 when z_D is valid, else z_RGB

Usage
  # one recording -> per-frame CSV, summary, example figures
  python estimate_distance.py rec.r3d --marker-mm 141.0 --figs 3

  # moving-box demo video
  python estimate_distance.py moving.r3d --marker-mm 141.0 --video

  # whole stationary experiment (one recording per run/angle/station) -> step errors
  python estimate_distance.py data/*.r3d --marker-mm 141.0
    file names must contain  a<deg>_r<run>_d<tape cm>,  e.g.  a30_r2_d200.r3d
    (d = the tape distance you actually measured, in cm, e.g. d199.5 is fine)

Outputs go to ./results/<recording name>/ plus results/summary.csv and results/step_errors.csv.
"""
import argparse
import csv
import json
import os
import re
import time

import cv2
import numpy as np

from r3d_io import R3DReader

DICTS = {n: getattr(cv2.aruco, n) for n in dir(cv2.aruco) if n.startswith("DICT_")}


# ----------------------------------------------------------------------------- core
class MarkerEstimator:
    def __init__(self, marker_mm, dict_name="DICT_4X4_50", marker_id=0,
                 min_conf=2, shrink=0.5, min_px=4, marker_w_mm=None):
        # marker_mm = side along TL->BL (vertical on the box); marker_w_mm = side along TL->TR
        # (horizontal on the box). A printer stretch makes the marker a slight rectangle.
        self.L = marker_mm / 1000.0
        self.W = (marker_w_mm or marker_mm) / 1000.0
        self.marker_id = marker_id
        self.min_conf, self.shrink, self.min_px = min_conf, shrink, min_px
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTS[dict_name]), params)
        h, w = self.L / 2, self.W / 2
        # corner order = ArUco detector order TL, TR, BR, BL (also what SOLVEPNP_IPPE_SQUARE requires)
        self.obj = np.array([[-w, h, 0], [w, h, 0], [w, -h, 0], [-w, -h, 0]], dtype=np.float64)
        # IPPE_SQUARE assumes a square; a rectangle uses general planar IPPE (same method, same 4 points)
        self.pnp_flag = cv2.SOLVEPNP_IPPE_SQUARE if abs(self.W - self.L) < 1e-9 else cv2.SOLVEPNP_IPPE

    def rgb_pose(self, bgr, K, dist=None):
        t0 = time.perf_counter()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        out = {"detected": False}
        if ids is not None:
            hit = np.where(ids.ravel() == self.marker_id)[0]
            if len(hit):
                c = corners[hit[0]].reshape(4, 2).astype(np.float64)
                dist = np.zeros(5) if dist is None else dist
                ok, rvec, tvec = cv2.solvePnP(self.obj, c, K, dist, flags=self.pnp_flag)
                if ok:
                    proj, _ = cv2.projectPoints(self.obj, rvec, tvec, K, dist)
                    R, _ = cv2.Rodrigues(rvec)
                    n = R[:, 2]  # marker normal (points toward camera when facing it)
                    out.update(
                        detected=True, corners=c, rvec=rvec.ravel(), tvec=tvec.ravel(),
                        z_rgb=float(tvec[2, 0]),
                        reproj_px=float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - c) ** 2, 1)))),
                        view_angle_deg=float(np.degrees(np.arccos(np.clip(-n[2], -1, 1)))),
                        side_px=float(np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1))),
                    )
        out["t_rgb_ms"] = (time.perf_counter() - t0) * 1000
        return out

    def depth_region(self, corners, rgb_shape, depth_shape):
        """Polygon of the marker shrunk toward its centre, in depth-map pixels, and its mask."""
        H, W = rgb_shape[:2]
        dh, dw = depth_shape
        c = corners * np.array([dw / W, dh / H])
        ctr = c.mean(0)
        poly = ctr + self.shrink * (c - ctr)
        mask = np.zeros((dh, dw), np.uint8)
        cv2.fillPoly(mask, [np.round(poly * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        cx, cy = int(np.clip(round(ctr[0] - 0.5), 0, dw - 1)), int(np.clip(round(ctr[1] - 0.5), 0, dh - 1))
        mask[cy, cx] = 1  # always include the centre pixel (marker can be < 2 px wide at 4 m)
        return poly, mask.astype(bool)

    def depth_estimate(self, corners, rgb_shape, depth, conf):
        t0 = time.perf_counter()
        poly, mask = self.depth_region(corners, rgb_shape, depth.shape)
        valid = mask & np.isfinite(depth) & (depth > 0)
        if conf is not None:
            valid &= conf >= self.min_conf
        n_region, n_valid = int(mask.sum()), int(valid.sum())
        z_d = float(np.median(depth[valid])) if n_valid >= self.min_px else None
        return {"z_d": z_d, "depth_region_px": n_region, "depth_valid_px": n_valid,
                "poly": poly, "t_depth_ms": (time.perf_counter() - t0) * 1000}


# ----------------------------------------------------------------------------- drawing
def overlay_rgb(bgr, K, est, res, label="", dist=None):
    img = bgr.copy()
    s = max(1, img.shape[1] // 640)
    if res["detected"]:
        cv2.polylines(img, [np.round(res["corners"]).astype(np.int32)], True, (0, 255, 0), 2 * s)
        cv2.drawFrameAxes(img, K, np.zeros(5) if dist is None else dist, res["rvec"], res["tvec"], est.L * 0.6, 2 * s)
        zd = "n/a" if res.get("z_d") is None else f"{res['z_d']:.3f}"
        lines = [f"z_RGB {res['z_rgb']:.3f} m", f"z_D   {zd} m", f"z_F   {res['z_f']:.3f} m",
                 f"angle {res['view_angle_deg']:.0f} deg"]
    else:
        lines = ["marker not detected"]
    if label:
        lines.insert(0, label)
    for k, t in enumerate(lines):
        y = int((28 + 26 * k) * s)
        cv2.putText(img, t, (10 * s, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (0, 0, 0), 4 * s, cv2.LINE_AA)
        cv2.putText(img, t, (10 * s, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (255, 255, 255), 1 * s, cv2.LINE_AA)
    return img


def depth_panels(depth, conf, poly, height, vmax=5.0):
    d = np.nan_to_num(depth, nan=0.0)
    dcol = cv2.applyColorMap((np.clip(d / vmax, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dcol[d <= 0] = 0
    if conf is None:
        ccol = np.zeros_like(dcol)
    else:
        lut = np.array([[60, 60, 200], [60, 200, 230], [80, 200, 80]], np.uint8)  # low red, med yellow, high green (BGR)
        ccol = lut[np.clip(conf, 0, 2)]
    scale = height / depth.shape[0]
    out = []
    for p in (dcol, ccol):
        p = cv2.resize(p, (int(round(depth.shape[1] * scale)), height), interpolation=cv2.INTER_NEAREST)
        if poly is not None:
            cv2.polylines(p, [np.round(poly * scale).astype(np.int32)], True, (255, 255, 255), 2)
        out.append(p)
    return out


def figure(bgr, depth, conf, K, est, res, path, label="", dist=None):
    a = overlay_rgb(bgr, K, est, res, label, dist)
    h = 720
    a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h), interpolation=cv2.INTER_AREA)
    parts = [a]
    if res.get("detected"):  # zoomed crop around the marker (it is tiny at 3-4 m)
        c = res["corners"]
        ctr, half = c.mean(0), max(12.0, 1.5 * np.ptp(c, axis=0).max())
        x0, y0 = [int(max(0, v - half)) for v in ctr]
        x1, y1 = int(min(bgr.shape[1], ctr[0] + half)), int(min(bgr.shape[0], ctr[1] + half))
        crop = bgr[y0:y1, x0:x1].copy()
        f = h / crop.shape[0]
        crop = cv2.resize(crop, (int(crop.shape[1] * f), h), interpolation=cv2.INTER_NEAREST)
        cv2.polylines(crop, [np.round((c - [x0, y0] + 0.5) * f).astype(np.int32)], True, (0, 255, 0), 2)
        parts.append(crop)
    if depth is not None:
        parts += depth_panels(depth, conf, res.get("poly"), h)
    sep = np.full((h, 8, 3), 255, np.uint8)
    row = parts[0]
    for p in parts[1:]:
        row = np.hstack([row, sep, p])
    cv2.imwrite(path, row)


# ----------------------------------------------------------------------------- per recording
_CALIB = {}


def get_K(rd, i, shape, args):
    """Record3D/ARKit intrinsics by default; --calib uses your ChArUco calibration instead."""
    if not args.calib:
        return rd.intrinsics(i, shape), None
    c = _CALIB.get("json") or json.load(open(args.calib))
    _CALIB["json"] = c
    if c.get("mode") == "arkit_ratio":
        # keep ARKit's per-frame K (it follows autofocus), scaled by calibrated/ARKit focal ratio
        # measured at the calibration's lens state; principal point and distortion from the calibration
        K = rd.intrinsics(i, shape)
        sx, sy = shape[1] / c["image_size_wh"][0], shape[0] / c["image_size_wh"][1]
        K[0, 0] *= c["ratio_fx"]
        K[1, 1] *= c["ratio_fy"]
        if not c.get("keep_arkit_principal_point"):
            K[0, 2] = c["K"][0][2] * sx
            K[1, 2] = c["K"][1][2] * sy
        return K, np.array(c["dist_k1k2p1p2k3"], float)
    if "K" not in _CALIB:
        K = np.array(c["K"], float)
        w, h = c["image_size_wh"]
        if (shape[1], shape[0]) != (w, h):
            K[0] *= shape[1] / w
            K[1] *= shape[0] / h
        _CALIB.update(K=K, dist=np.array(c["dist_k1k2p1p2k3"], float))
    return _CALIB["K"], _CALIB["dist"]


def parse_name(path):
    m = re.search(r"a(\d+)_r(\d+)_d(\d+(?:\.\d+)?)", os.path.basename(path))
    return None if m is None else {"angle": int(m.group(1)), "run": int(m.group(2)),
                                   "tape_m": float(m.group(3)) / 100.0}


def process(path, est, args):
    rd = R3DReader(path)
    name = os.path.splitext(os.path.basename(path.rstrip("/")))[0]
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    print(rd.describe())

    ids = rd.frame_ids[args.start:args.end if args.end else None:args.stride]
    rows, writer, det_frames = [], None, []
    for i in ids:
        bgr = rd.rgb(i)
        K, dist = get_K(rd, i, bgr.shape, args)
        res = est.rgb_pose(bgr, K, dist)
        depth = conf = None
        res.update(z_d=None, depth_region_px=0, depth_valid_px=0, t_depth_ms=0.0, poly=None)
        if res["detected"]:
            depth, conf = rd.depth(i), (None if args.ignore_conf else rd.conf(i))
            if depth is not None:
                res.update(est.depth_estimate(res["corners"], bgr.shape, depth, conf))
            res["z_f"] = res["z_rgb"] if res["z_d"] is None else 0.5 * (res["z_rgb"] + res["z_d"])
            det_frames.append(i)
        row = {"frame": i, "time_s": round((i - rd.frame_ids[0]) / rd.fps, 4),
               "detected": int(res["detected"])}
        for k in ("z_rgb", "z_d", "z_f", "view_angle_deg", "reproj_px", "side_px"):
            v = res.get(k)
            row[k] = "" if v is None else round(v, 5)
        tv = res.get("tvec")
        row.update(tx="" if tv is None else round(tv[0], 5), ty="" if tv is None else round(tv[1], 5),
                   depth_region_px=res["depth_region_px"], depth_valid_px=res["depth_valid_px"],
                   t_rgb_ms=round(res["t_rgb_ms"], 3), t_depth_ms=round(res["t_depth_ms"], 3))
        rows.append(row)

        if args.video:
            if writer is None:
                vh = 720
                vw = int(bgr.shape[1] * vh / bgr.shape[0]) // 2 * 2
                writer = cv2.VideoWriter(os.path.join(out_dir, f"{name}_overlay.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), rd.fps / args.stride, (vw, vh))
            vis = overlay_rgb(bgr, K, est, res, f"t={row['time_s']:.2f}s", dist)
            writer.write(cv2.resize(vis, (vw, vh), interpolation=cv2.INTER_AREA))

    if writer is not None:
        writer.release()

    with open(os.path.join(out_dir, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # example figures (evenly spaced detected frames, plus first undetected one if any)
    if args.figs and det_frames:
        picks = [det_frames[int(k)] for k in np.linspace(0, len(det_frames) - 1, min(args.figs, len(det_frames)))]
        for i in sorted(set(picks)):
            bgr = rd.rgb(i)
            K, dist = get_K(rd, i, bgr.shape, args)
            res = est.rgb_pose(bgr, K, dist)
            depth, conf = rd.depth(i), (None if args.ignore_conf else rd.conf(i))
            res.update(z_d=None, poly=None)
            if depth is not None:
                res.update(est.depth_estimate(res["corners"], bgr.shape, depth, conf))
            res["z_f"] = res["z_rgb"] if res["z_d"] is None else 0.5 * (res["z_rgb"] + res["z_d"])
            figure(bgr, depth, conf, K, est, res, os.path.join(out_dir, f"fig_frame{i:05d}.png"), name, dist)

    s = summarize(rows)
    s.update(recording=name, **(parse_name(path) or {}))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    print(f"  detected {s['n_detected']}/{s['n_frames']} ({100*s['detection_rate']:.0f}%), "
          f"valid depth {100*s['valid_depth_rate']:.0f}% of detected | median z_RGB {fmt(s['z_rgb_med'])} "
          f"z_D {fmt(s['z_d_med'])} z_F {fmt(s['z_f_med'])} m | RGB {s['t_rgb_ms_mean']:.1f} ms/frame")
    return s


def fmt(v):
    return "n/a" if v is None else f"{v:.3f}"


def summarize(rows):
    n = len(rows)
    det = [r for r in rows if r["detected"]]
    zr = [r["z_rgb"] for r in det]
    zd = [r["z_d"] for r in det if r["z_d"] != ""]
    # matched frames: both estimates available -> fair comparison
    matched = [r for r in det if r["z_d"] != ""]
    med = lambda v: float(np.median(v)) if len(v) else None
    iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25]))) if len(v) else None
    return {
        "n_frames": n, "n_detected": len(det), "n_valid_depth": len(zd),
        "detection_rate": len(det) / n if n else 0.0,
        "valid_depth_rate": len(zd) / len(det) if det else 0.0,
        "fused_availability": len(zd) / n if n else 0.0,  # frames where z_F uses depth, over ALL frames
        "z_rgb_med": med(zr), "z_rgb_iqr": iqr(zr),
        "z_d_med": med(zd), "z_d_iqr": iqr(zd),
        "z_f_med": med([r["z_f"] for r in det]),
        "z_rgb_med_matched": med([r["z_rgb"] for r in matched]),
        "z_d_med_matched": med([r["z_d"] for r in matched]),
        "z_f_med_matched": med([r["z_f"] for r in matched]),
        "view_angle_med": med([r["view_angle_deg"] for r in det]),
        "t_rgb_ms_mean": float(np.mean([r["t_rgb_ms"] for r in rows])) if rows else 0.0,
        "t_depth_ms_mean": float(np.mean([r["t_depth_ms"] for r in det])) if det else 0.0,
    }


def step_errors(summaries, out):
    """Eq. (1): e = (z_{j+1} - z_j) - (d_{j+1} - d_j), per (angle, run), adjacent stations.
    Uses matched-frame medians so all three methods are compared on the same frames."""
    groups = {}
    for s in summaries:
        if "tape_m" in s:
            groups.setdefault((s["angle"], s["run"]), []).append(s)
    rows = []
    for (a, r), ss in sorted(groups.items()):
        ss.sort(key=lambda s: s["tape_m"])
        for s0, s1 in zip(ss, ss[1:]):
            row = {"angle": a, "run": r, "from_m": round(s0["tape_m"], 4), "to_m": round(s1["tape_m"], 4),
                   "tape_step_m": round(s1["tape_m"] - s0["tape_m"], 4)}
            for m in ("z_rgb", "z_d", "z_f"):
                z0, z1 = s0[f"{m}_med_matched"], s1[f"{m}_med_matched"]
                row[f"e_{m}"] = "" if z0 is None or z1 is None else round((z1 - z0) - row["tape_step_m"], 5)
            rows.append(row)
    if rows:
        with open(os.path.join(out, "step_errors.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nMean |step error| (m) by method:")
        for m in ("z_rgb", "z_d", "z_f"):
            e = [abs(r[f"e_{m}"]) for r in rows if r[f"e_{m}"] != ""]
            print(f"  {m:6s} n={len(e):3d}  MAE={np.mean(e):.4f}  SD={np.std(e):.4f}" if e else f"  {m}: no data")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help=".r3d files or unzipped .r3d folders")
    ap.add_argument("--marker-mm", type=float, required=True, help="MEASURED black-square side in mm (vertical, TL->BL)")
    ap.add_argument("--marker-w-mm", type=float, default=None,
                    help="MEASURED horizontal side (TL->TR) in mm if it differs (printer stretch); default = --marker-mm")
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--min-conf", type=int, default=2, help="ARKit confidence to keep: 2=high only, 1=medium+")
    ap.add_argument("--ignore-conf", action="store_true", help="do not use the confidence map")
    ap.add_argument("--shrink", type=float, default=0.5, help="fraction of marker side sampled for depth")
    ap.add_argument("--min-px", type=int, default=4, help="min valid depth pixels for z_D")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--figs", type=int, default=2, help="example figures to save per recording")
    ap.add_argument("--video", action="store_true", help="write an overlay video (moving-box demo)")
    ap.add_argument("--calib", default="", help="calibration.json from calibrate_charuco.py (default: Record3D K)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    est = MarkerEstimator(args.marker_mm, args.dict, args.id, args.min_conf, args.shrink, args.min_px, args.marker_w_mm)
    summaries = [process(p, est, args) for p in args.inputs]

    keys = list(summaries[0].keys())
    for s in summaries[1:]:
        keys += [k for k in s if k not in keys]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summaries)
    step_errors(summaries, args.out)


if __name__ == "__main__":
    main()
