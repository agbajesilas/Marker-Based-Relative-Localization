"""Reader for Record3D .r3d exports (LiDAR 3D videos).

A .r3d file is a ZIP archive containing:
  metadata            JSON: K (3x3, column-major), w, h (RGB size), dw, dh (depth size), fps, ...
  rgbd/<i>.jpg        RGB frame i
  rgbd/<i>.depth      LZFSE-compressed float32 depth in metres, shape (dh, dw)
  rgbd/<i>.conf       LZFSE-compressed uint8 ARKit confidence (0 low, 1 medium, 2 high)

You can pass either the .r3d file itself or a folder you unzipped it into.
Depth decoding needs one of:  pip install pyliblzfse   OR   pip install lzfse
"""
import io
import json
import os
import re
import zipfile

import cv2
import numpy as np

try:  # pyliblzfse (used in Record3D's own examples)
    import liblzfse as _lz
    _decompress = _lz.decompress
except ImportError:
    try:  # alternative package with the same function
        import lzfse as _lz
        _decompress = _lz.decompress
    except ImportError:
        _decompress = None


class R3DReader:
    def __init__(self, path):
        self.path = path
        if os.path.isdir(path):
            self._zip = None
            names = []
            for root, _, files in os.walk(path):
                for f in files:
                    names.append(os.path.relpath(os.path.join(root, f), path).replace(os.sep, "/"))
        else:
            self._zip = zipfile.ZipFile(path)
            names = self._zip.namelist()
        self._names = set(names)

        meta_name = next((n for n in names if n.split("/")[-1] in ("metadata", "metadata.json")), None)
        if meta_name is None:
            raise FileNotFoundError(f"No metadata file found in {path}")
        self.meta = json.loads(self._read(meta_name).decode("utf-8"))
        self._prefix = meta_name[: -len(meta_name.split("/")[-1])]  # folder containing metadata

        idx = []
        for n in names:
            m = re.search(r"rgbd/(\d+)\.jpg$", n)
            if m:
                idx.append(int(m.group(1)))
        self.frame_ids = sorted(idx)
        if not self.frame_ids:
            raise FileNotFoundError(f"No rgbd/<i>.jpg frames found in {path}")

        self.w = int(self.meta.get("w", 0))
        self.h = int(self.meta.get("h", 0))
        self.dw = int(self.meta.get("dw", 0))
        self.dh = int(self.meta.get("dh", 0))
        self.fps = float(self.meta.get("fps", 30) or 30)
        # Record3D stores K column-major -> transpose
        self.K = np.array(self.meta["K"], dtype=np.float64).reshape(3, 3).T
        self._per_frame = self.meta.get("perFrameIntrinsicCoeffs")

    # ---------- low level ----------
    def _read(self, name):
        if self._zip is not None:
            return self._zip.read(name)
        with open(os.path.join(self.path, name), "rb") as f:
            return f.read()

    def _name(self, i, ext):
        cand = f"{self._prefix}rgbd/{i}.{ext}"
        return cand if cand in self._names else None

    # ---------- public API ----------
    def __len__(self):
        return len(self.frame_ids)

    def rgb(self, i):
        buf = np.frombuffer(self._read(self._name(i, "jpg")), np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)  # BGR

    def _lzfse(self, i, ext, dtype):
        name = self._name(i, ext)
        if name is None:
            return None
        if _decompress is None:
            raise ImportError("Install an LZFSE decoder: pip install pyliblzfse  (or: pip install lzfse)")
        arr = np.frombuffer(_decompress(self._read(name)), dtype=dtype)
        if self.dw and self.dh and arr.size == self.dw * self.dh:
            return arr.reshape(self.dh, self.dw)
        # metadata without dw/dh: assume 256x192 in the RGB image's orientation
        for shp in ((192, 256), (256, 192)):
            if arr.size == shp[0] * shp[1]:
                if self.h and self.w and (shp[0] > shp[1]) == (self.h > self.w):
                    self.dh, self.dw = shp
                    return arr.reshape(shp)
        raise ValueError(f"Cannot infer depth shape for {name} ({arr.size} values)")

    def depth(self, i):
        """Depth in metres, float32 (dh, dw). Returns None if missing."""
        return self._lzfse(i, "depth", np.float32)

    def conf(self, i):
        """ARKit confidence uint8 (dh, dw): 0 low, 1 medium, 2 high. None if missing."""
        return self._lzfse(i, "conf", np.uint8)

    def intrinsics(self, i, img_shape=None):
        """3x3 K for frame i, rescaled if the decoded image size differs from metadata w,h."""
        K = self.K.copy()
        pf = self._per_frame
        if isinstance(pf, list) and len(pf) > 0:
            j = self.frame_ids.index(i) if i in self.frame_ids else i
            j = min(j, len(pf) - 1)
            c = pf[j]
            if len(c) == 4:  # fx, fy, cx, cy
                K = np.array([[c[0], 0, c[2]], [0, c[1], c[3]], [0, 0, 1]], dtype=np.float64)
            elif len(c) == 9:
                K = np.array(c, dtype=np.float64).reshape(3, 3).T
        if img_shape is not None and self.w and self.h:
            H, W = img_shape[:2]
            if (W, H) != (self.w, self.h):
                K[0, :] *= W / self.w
                K[1, :] *= H / self.h
        return K

    def describe(self):
        return (f"{os.path.basename(self.path)}: {len(self)} frames, RGB {self.w}x{self.h}, "
                f"depth {self.dw}x{self.dh}, fps {self.fps:g}, "
                f"fx={self.K[0,0]:.1f} fy={self.K[1,1]:.1f} cx={self.K[0,2]:.1f} cy={self.K[1,2]:.1f}, "
                f"per-frame K: {'yes' if self._per_frame else 'no'}")
