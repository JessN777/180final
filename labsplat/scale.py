"""Real-world scale for a COLMAP model, from whichever source the recording supports.

Order (``scale.order``): sensor depth -> device poses (ARKit/ARCore/SDK odometry) -> a printed
ArUco/AprilTag marker of known size -> a user-measured distance between two image points.
If none applies the model stays unscaled; ``metric=False`` is recorded and every metre-based
threshold is converted with an *assumed* metres-per-unit (``scale.assumed_median_depth_m``
divided by the median observation depth), so the pipeline still runs with sensible tolerances.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .camera import CameraModel, camera_from_colmap
from .colmap_io import Model
from .geometry import robust_umeyama
from .recording import Recording, frame_index


@dataclass
class ScaleEstimate:
    method: str                 # depth | device_poses | marker | user_distance | none
    scale: float                # metres per model unit (assumed when metric is False)
    metric: bool
    spread: float = float("nan")   # relative spread (rel. MAD for depth, residual/extent for poses, edge MAD for markers)
    n: int = 0
    offset: int = 0
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"method": self.method, "scale": self.scale, "metric": self.metric, "rel_mad": self.spread,
                "n": self.n, "n_obs": self.n, "offset": self.offset, **self.details}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def median_observation_depth(model: Model) -> float:
    """Median depth (model units) of observed 3D points in their cameras -- a scene-size yardstick."""
    zs = []
    pts = model.points3D
    for im in model.images.values():
        ids = im.point3D_ids[im.point3D_ids >= 0]
        if len(ids) == 0:
            continue
        ids = ids[:: max(1, len(ids) // 200)]
        X = np.stack([pts[int(i)].xyz for i in ids if int(i) in pts]) if any(int(i) in pts for i in ids) else None
        if X is None:
            continue
        z = (X @ im.R.T + im.tvec)[:, 2]
        zs.append(z[z > 0])
    if not zs:
        cs = np.stack([im.center for im in model.images.values()])
        return float(np.median(np.linalg.norm(cs - cs.mean(0), axis=1))) or 1.0
    return float(np.median(np.concatenate(zs)))


def triangulate(obs: list[tuple[np.ndarray, np.ndarray, CameraModel, np.ndarray]]) -> Optional[np.ndarray]:
    """Multi-view DLT on undistorted normalised coordinates. obs: (R_cam, t_cam, camera, xy pixel)."""
    if len(obs) < 2:
        return None
    A = []
    for R, t, cam, xy in obs:
        n = cam.undistort_points(np.asarray(xy, float).reshape(1, 2))[0]
        P = np.hstack([R, t.reshape(3, 1)])
        A.append(n[0] * P[2] - P[0])
        A.append(n[1] * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    X = Vt[-1]
    if abs(X[3]) < 1e-12:
        return None
    return X[:3] / X[3]


def _cams(model: Model) -> dict:
    return {cid: camera_from_colmap(c) for cid, c in model.cameras.items()}


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------

def from_device_poses(model: Model, rec: Recording, min_n: int = 10, name_to_index=frame_index) -> Optional[ScaleEstimate]:
    poses = rec.device_poses()
    if not poses:
        return None
    src, dst = [], []
    for im in model.images.values():
        try:
            k = name_to_index(im.name)
        except ValueError:
            continue
        if k in poses:
            src.append(im.center)
            dst.append(poses[k][:3, 3])
    if len(src) < max(min_n, 3):
        return None
    src, dst = np.asarray(src), np.asarray(dst)
    extent = float(np.median(np.linalg.norm(dst - np.median(dst, 0), axis=1))) or 1e-9
    res = robust_umeyama(src, dst, rounds=5, k=3.0, floor=0.02 * extent)
    resid = float(np.median(res.residuals[res.inliers]))
    return ScaleEstimate("device_poses", float(res.sim3.s), True, resid / extent, int(res.inliers.sum()),
                         details={"residual_m_median": resid, "trajectory_extent_m": extent})


def detect_markers(rgb: np.ndarray, dict_name: str):
    import cv2
    aruco = cv2.aruco
    d = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    if hasattr(aruco, "ArucoDetector"):
        params = aruco.DetectorParameters()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = aruco.ArucoDetector(d, params).detectMarkers(grey)
    else:  # OpenCV < 4.7
        corners, ids, _ = aruco.detectMarkers(grey, d)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def from_marker(model: Model, rec: Recording, size_m: Optional[float], dict_name: str = "DICT_4X4_50",
                marker_id: Optional[int] = None, load_rgb=None, name_to_index=frame_index,
                max_images: int = 300) -> Optional[ScaleEstimate]:
    """Triangulate the corners of every marker seen in >= 2 registered images; scale = size / edge."""
    if not size_m:
        return None
    load_rgb = load_rgb or (lambda im: rec.load_color(name_to_index(im.name)))
    cams = _cams(model)
    ims = model.sorted_images()
    ims = ims[:: max(1, len(ims) // max_images)]
    obs: dict[tuple[int, int], list] = {}
    for im in ims:
        try:
            found = detect_markers(load_rgb(im), dict_name)
        except (FileNotFoundError, ValueError):
            continue
        for mid, corners in found.items():
            if marker_id is not None and mid != marker_id:
                continue
            for k in range(4):
                obs.setdefault((mid, k), []).append((im.R, im.tvec, cams[im.camera_id], corners[k]))
    edges = []
    by_marker: dict[int, dict] = {}
    for (mid, k), o in obs.items():
        X = triangulate(o)
        if X is not None:
            by_marker.setdefault(mid, {})[k] = X
    for mid, cs in by_marker.items():
        for a in range(4):
            b = (a + 1) % 4
            if a in cs and b in cs:
                edges.append(np.linalg.norm(cs[a] - cs[b]))
    if len(edges) < 2:
        return None
    e = np.asarray(edges)
    med = float(np.median(e))
    return ScaleEstimate("marker", size_m / med, True, float(np.median(np.abs(e - med)) / med), len(edges),
                         details={"markers": sorted(by_marker), "edge_units_median": med, "marker_size_m": size_m})


def from_user_distance(model: Model, ud: Optional[dict]) -> Optional[ScaleEstimate]:
    """``ud = {a: [[image, x, y], ...], b: [[image, x, y], ...], metres: d}`` (each point in >= 2 images)."""
    if not ud:
        return None
    cams = _cams(model)
    by = model.image_by_name()

    def tri(obs):
        o = [(by[n].R, by[n].tvec, cams[by[n].camera_id], np.array([x, y], float)) for n, x, y in obs if n in by]
        return triangulate(o)
    A, B = tri(ud.get("a", [])), tri(ud.get("b", []))
    if A is None or B is None:
        raise ValueError("scale.user_distance: each point needs >= 2 observations in registered images")
    d = float(np.linalg.norm(A - B))
    return ScaleEstimate("user_distance", float(ud["metres"]) / d, True, float("nan"), 1,
                         details={"distance_units": d, "metres": float(ud["metres"])})


def unscaled(model: Model, assumed_median_depth_m: float) -> ScaleEstimate:
    z = median_observation_depth(model)
    return ScaleEstimate("none", assumed_median_depth_m / z, False, float("nan"), 0,
                         details={"median_obs_depth_units": z, "assumed_median_depth_m": assumed_median_depth_m,
                                  "warning": "NO REAL-WORLD SCALE: sizes and distances are in arbitrary units"})


def non_depth_scale(model: Model, rec: Recording, cfg, log: Callable = lambda *a, **k: None,
                    name_to_index=frame_index) -> ScaleEstimate:
    """First applicable non-depth source in ``scale.order``; else unscaled."""
    sc = cfg.scale
    for method in sc.order:
        est = None
        if method == "device_poses":
            est = from_device_poses(model, rec, sc.min_device_poses, name_to_index)
        elif method == "marker":
            est = from_marker(model, rec, sc.marker_size_m, sc.marker_dict, sc.marker_id, name_to_index=name_to_index)
        elif method == "user_distance":
            est = from_user_distance(model, sc.user_distance)
        elif method == "depth":
            continue
        else:
            raise ValueError(f"unknown scale method {method!r}")
        log("scale_source", method=method, ok=est is not None,
            scale=est.scale if est else float("nan"), n=est.n if est else 0)
        if est is not None:
            return est
    est = unscaled(model, sc.assumed_median_depth_m)
    log("scale_source", method="none", warning="no real-world scale available; output is unscaled",
        assumed_m_per_unit=est.scale)
    return est
