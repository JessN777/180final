"""Camera models with lens distortion (COLMAP parameter order, OpenCV maths).

COLMAP's SIMPLE_RADIAL / RADIAL / OPENCV / FULL_OPENCV distortion is OpenCV's standard
model with some coefficients fixed at 0, and OPENCV_FISHEYE is ``cv2.fisheye``. Keypoints
and principal points share one pixel convention, so no half-pixel shift is needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# model -> names of params in COLMAP order
PARAM_NAMES = {
    "SIMPLE_PINHOLE": ("f", "cx", "cy"),
    "PINHOLE": ("fx", "fy", "cx", "cy"),
    "SIMPLE_RADIAL": ("f", "cx", "cy", "k"),
    "RADIAL": ("f", "cx", "cy", "k1", "k2"),
    "OPENCV": ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"),
    "OPENCV_FISHEYE": ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"),
    "FULL_OPENCV": ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"),
}


@dataclass
class CameraModel:
    model: str
    width: int
    height: int
    params: np.ndarray
    known: bool = True              # False: a prior (EXIF / default FOV) that COLMAP should refine
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.model not in PARAM_NAMES:
            raise ValueError(f"unsupported camera model {self.model}")
        self.params = np.asarray(self.params, dtype=np.float64)
        if len(self.params) != len(PARAM_NAMES[self.model]):
            raise ValueError(f"{self.model} needs {len(PARAM_NAMES[self.model])} params, got {len(self.params)}")

    # -- constructors -------------------------------------------------------
    @staticmethod
    def pinhole(fx, fy, cx, cy, width, height, known=True) -> "CameraModel":
        return CameraModel("PINHOLE", int(width), int(height), np.array([fx, fy, cx, cy], float), known)

    @staticmethod
    def from_opencv(K, dist, width, height, fisheye: bool = False, known: bool = True) -> "CameraModel":
        K = np.asarray(K, float)
        d = np.zeros(8) if dist is None else np.asarray(dist, float).ravel()
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        if fisheye:
            d = np.pad(d, (0, max(0, 4 - len(d))))[:4]
            return CameraModel("OPENCV_FISHEYE", width, height, np.r_[fx, fy, cx, cy, d], known)
        if not np.any(np.abs(d) > 0):
            return CameraModel.pinhole(fx, fy, cx, cy, width, height, known)
        d = np.pad(d, (0, max(0, 8 - len(d))))
        if np.any(np.abs(d[4:8]) > 0):  # k3, k4.. -> FULL_OPENCV (k1 k2 p1 p2 k3 k4 k5 k6)
            return CameraModel("FULL_OPENCV", width, height, np.r_[fx, fy, cx, cy, d[:8]], known)
        return CameraModel("OPENCV", width, height, np.r_[fx, fy, cx, cy, d[:4]], known)

    @staticmethod
    def from_fov(width, height, fov_deg: float, model: str = "SIMPLE_RADIAL") -> "CameraModel":
        """Prior from a horizontal-ish field of view across the long side (unknown camera)."""
        f = 0.5 * max(width, height) / np.tan(np.radians(fov_deg) / 2)
        return CameraModel.prior(model, width, height, f)

    @staticmethod
    def prior(model: str, width: int, height: int, f: float) -> "CameraModel":
        cx, cy = width / 2.0, height / 2.0
        n = len(PARAM_NAMES[model])
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            p = [f, cx, cy] + [0.0] * (n - 3)
        else:
            p = [f, f, cx, cy] + [0.0] * (n - 4)
        return CameraModel(model, int(width), int(height), np.array(p, float), known=False)

    @staticmethod
    def from_dict(d: dict) -> "CameraModel":
        return CameraModel(d["model"], int(d["width"]), int(d["height"]), np.asarray(d["params"], float),
                           bool(d.get("known", True)), dict(d.get("meta", {})))

    def to_dict(self) -> dict:
        return {"model": self.model, "width": self.width, "height": self.height, "params": self.params.tolist(),
                "known": self.known, "meta": self.meta}

    # -- accessors -----------------------------------------------------------
    @property
    def fx(self) -> float:
        return float(self.params[0])

    @property
    def fy(self) -> float:
        return float(self.params[0] if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL") else self.params[1])

    @property
    def cx(self) -> float:
        return float(self.params[1] if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL") else self.params[2])

    @property
    def cy(self) -> float:
        return float(self.params[2] if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL") else self.params[3])

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def is_fisheye(self) -> bool:
        return self.model == "OPENCV_FISHEYE"

    def dist(self) -> np.ndarray:
        """OpenCV distortion vector (k1,k2,p1,p2[,k3,k4,k5,k6]) or fisheye (k1..k4)."""
        p, m = self.params, self.model
        if m in ("SIMPLE_PINHOLE", "PINHOLE"):
            return np.zeros(4)
        if m == "SIMPLE_RADIAL":
            return np.array([p[3], 0, 0, 0.0])
        if m == "RADIAL":
            return np.array([p[3], p[4], 0, 0.0])
        if m == "OPENCV":
            return p[4:8].copy()
        if m == "OPENCV_FISHEYE":
            return p[4:8].copy()
        if m == "FULL_OPENCV":
            return p[4:12].copy()
        raise AssertionError(m)

    @property
    def has_distortion(self) -> bool:
        return bool(np.any(np.abs(self.dist()) > 1e-12))

    def colmap_params(self) -> str:
        return ",".join(repr(float(x)) for x in self.params)

    def group_key(self) -> tuple:
        return (self.model, self.width, self.height, tuple(np.round(self.params, 6)), self.known)

    # -- geometry --------------------------------------------------------------
    def undistort_points(self, xy) -> np.ndarray:
        """Pixels -> normalised image coordinates (x/z, y/z) with distortion removed."""
        import cv2
        xy = np.asarray(xy, np.float64).reshape(-1, 1, 2)
        if len(xy) == 0:
            return np.zeros((0, 2))
        if not self.has_distortion:
            K = self.K()
            out = (xy.reshape(-1, 2) - [K[0, 2], K[1, 2]]) / [K[0, 0], K[1, 1]]
            return out
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)
        if self.is_fisheye:
            try:
                out = cv2.fisheye.undistortPoints(xy, self.K(), self.dist(), criteria=crit)
            except TypeError:
                out = cv2.fisheye.undistortPoints(xy, self.K(), self.dist())
        elif hasattr(cv2, "undistortPointsIter"):
            out = cv2.undistortPointsIter(xy, self.K(), self.dist(), None, None, crit)
        else:
            out = cv2.undistortPoints(xy, self.K(), self.dist())
        n = out.reshape(-1, 2).astype(np.float64)
        # polish with a few Newton-style steps so every OpenCV version gives the same accuracy
        target = xy.reshape(-1, 2)
        f = np.array([self.fx, self.fy])
        for _ in range(20):
            err = self.project(np.c_[n, np.ones(len(n))]) - target
            if np.abs(err).max() < 1e-9:
                break
            n -= err / f
        return n

    def unproject(self, xy, z) -> np.ndarray:
        """Pixels + depth (along the optical axis) -> camera-frame 3D points."""
        n = self.undistort_points(xy)
        z = np.asarray(z, np.float64).reshape(-1)
        return np.stack([n[:, 0] * z, n[:, 1] * z, z], 1)

    def project(self, Xc) -> np.ndarray:
        """Camera-frame 3D points -> pixels (with distortion)."""
        import cv2
        Xc = np.asarray(Xc, np.float64).reshape(-1, 1, 3)
        if len(Xc) == 0:
            return np.zeros((0, 2))
        z = np.zeros(3)
        if self.is_fisheye:
            out, _ = cv2.fisheye.projectPoints(Xc, z, z, self.K(), self.dist())
        else:
            out, _ = cv2.projectPoints(Xc, z, z, self.K(), self.dist())
        return out.reshape(-1, 2)

    def undistort_maps(self, K_new, size_new):
        """cv2.remap maps from an undistorted (pinhole K_new, size_new=(w,h)) image to this camera."""
        import cv2
        if self.is_fisheye:
            return cv2.fisheye.initUndistortRectifyMap(self.K(), self.dist(), np.eye(3), K_new, size_new, cv2.CV_32FC1)
        return cv2.initUndistortRectifyMap(self.K(), self.dist(), None, K_new, size_new, cv2.CV_32FC1)

    def fov_deg(self) -> float:
        """Field of view across the long side (pinhole approximation)."""
        f = self.fx if self.width >= self.height else self.fy
        return float(np.degrees(2 * np.arctan(0.5 * max(self.width, self.height) / f)))


def focal_from_35mm(f35: float, width: int, height: int) -> float:
    """EXIF FocalLengthIn35mmFilm -> pixels (36 mm full-frame width spans the long side)."""
    return float(f35) / 36.0 * max(width, height)


def camera_from_colmap(cam) -> CameraModel:
    """colmap_io.Camera -> CameraModel (estimated -> known)."""
    model = cam.model
    if model not in PARAM_NAMES:
        raise ValueError(f"unsupported COLMAP camera model {model}")
    return CameraModel(model, cam.width, cam.height, np.asarray(cam.params, float), True)
