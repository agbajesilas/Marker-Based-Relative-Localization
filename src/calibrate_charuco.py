"""Calibrate the iPhone RGB camera from a Record3D recording of the ChArUco board,
and compare the result with the intrinsics Record3D/ARKit already provides.

Record a slow 20-40 s Record3D video of the board (flat, rigid, well lit):
  - fill most of the frame, then tilt the board ~30-45 deg left/right/up/down,
  - move it into all four corners of the image, and vary distance (~0.4-1.0 m),
  - avoid motion blur; keep the SAME Record3D settings you will use for the experiment.

Usage
  python calibrate_charuco.py calib.r3d --square-mm 35.0 --marker-mm 26.0
  (use the sizes you MEASURED on your print)

Also accepts a video file (.mp4/.mov) or a folder of images.
Writes calibration.json with K, distortion, RMS error, and the Record3D K for comparison.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np


def frames_from(path, stride):
    if path.lower().endswith((".mp4", ".mov", ".m4v")):
        cap = cv2.VideoCapture(path)
        k = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if k % stride == 0:
                yield k, f
            k += 1
        return
    if os.path.isdir(path) and not os.path.exists(os.path.join(path, "metadata")):
        files = sorted(glob.glob(os.path.join(path, "*.jpg")) + glob.glob(os.path.join(path, "*.png")))
        for k, f in enumerate(files[::stride]):
            yield k, cv2.imread(f)
        return
    from r3d_io import R3DReader
    rd = R3DReader(path)
    for i in rd.frame_ids[::stride]:
        yield i, rd.rgb(i)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--square-mm", type=float, default=35.0)
    ap.add_argument("--marker-mm", type=float, default=26.0)
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--dict", default="DICT_5X5_100")
    ap.add_argument("--stride", type=int, default=5, help="use every Nth frame")
    ap.add_argument("--max-views", type=int, default=40)
    ap.add_argument("--min-corners", type=int, default=12)
    ap.add_argument("--out", default="calibration.json")
    args = ap.parse_args()

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    board = cv2.aruco.CharucoBoard((args.cols, args.rows), args.square_mm / 1000, args.marker_mm / 1000, d)
    det = cv2.aruco.CharucoDetector(board)

    views, size = [], None
    for k, img in frames_from(args.input, args.stride):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        cc, ci, _, _ = det.detectBoard(gray)
        if ci is None or len(ci) < args.min_corners:
            continue
        obj, imgp = board.matchImagePoints(cc, ci)
        if obj is not None and len(obj) >= args.min_corners:
            views.append((k, obj, imgp))
    print(f"usable views: {len(views)}")
    if len(views) < 8:
        raise SystemExit("Too few usable views (<8). Record more varied, sharper views of the board.")
    if len(views) > args.max_views:  # spread selection over the whole recording
        sel = np.linspace(0, len(views) - 1, args.max_views).round().astype(int)
        views = [views[i] for i in sel]

    objs = [v[1] for v in views]
    imgs = [v[2] for v in views]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, size, None, None)
    # per-view error, drop worst views (>2x median) once, recalibrate
    errs = []
    for o, ip, r, t in zip(objs, imgs, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, r, t, K, dist)
        errs.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - ip.reshape(-1, 2)) ** 2, 1)))))
    keep = [i for i, e in enumerate(errs) if e <= 2 * np.median(errs)]
    if len(keep) < len(objs) and len(keep) >= 8:
        objs = [objs[i] for i in keep]
        imgs = [imgs[i] for i in keep]
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, size, None, None)

    res = {"image_size_wh": list(size), "n_views": len(objs), "rms_px": rms,
           "K": K.tolist(), "dist_k1k2p1p2k3": dist.ravel().tolist(),
           "board": {"cols": args.cols, "rows": args.rows, "square_mm": args.square_mm,
                     "marker_mm": args.marker_mm, "dict": args.dict}}
    print(f"RMS reprojection error: {rms:.3f} px over {len(objs)} views (good: < ~0.5-1 px)")
    print("K =\n", np.array2string(K, precision=2))
    print("dist =", np.array2string(dist.ravel(), precision=4))

    try:
        from r3d_io import R3DReader
        rd = R3DReader(args.input)
        Kr = rd.intrinsics(rd.frame_ids[0], (size[1], size[0]))
        res["K_record3d"] = Kr.tolist()
        print("\nRecord3D (ARKit) K for the same image size =\n", np.array2string(Kr, precision=2))
        for name, a, b in (("fx", K[0, 0], Kr[0, 0]), ("fy", K[1, 1], Kr[1, 1]),
                           ("cx", K[0, 2], Kr[0, 2]), ("cy", K[1, 2], Kr[1, 2])):
            print(f"  {name}: calib {a:8.2f}  record3d {b:8.2f}  diff {100*(a-b)/b:+.2f}%")
        print("A focal-length difference of X% shifts z_RGB by roughly X% (e.g. 1% = 4 cm at 4 m).")
    except Exception:
        pass

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
