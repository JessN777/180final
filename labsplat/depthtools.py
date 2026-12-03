"""Depth helpers used by the input adapters: reprojection, upsampling, confidence, pairing."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .camera import CameraModel


def reproject_depth(depth_m: np.ndarray, cam_d: CameraModel, cam_c: CameraModel, T_c_d: np.ndarray,
                    min_m: float = 0.0) -> np.ndarray:
    """Depth image from the depth camera -> depth on the colour pixel grid (z-buffer, nearest wins).

    ``T_c_d`` (4x4) maps depth-camera coordinates to colour-camera coordinates.
    Output is in metres along the colour camera's optical axis; 0 = no reading.
    """
    h, w = depth_m.shape
    v, u = np.nonzero(depth_m > min_m)
    if len(u) == 0:
        return np.zeros((cam_c.height, cam_c.width), np.float32)
    z = depth_m[v, u].astype(np.float64)
    X = cam_d.unproject(np.stack([u + 0.5, v + 0.5], 1), z)
    Xc = X @ T_c_d[:3, :3].T + T_c_d[:3, 3]
    ok = Xc[:, 2] > 1e-6
    Xc = Xc[ok]
    uv = cam_c.project(Xc)
    ui = np.floor(uv[:, 0]).astype(np.int64)
    vi = np.floor(uv[:, 1]).astype(np.int64)
    inb = (ui >= 0) & (ui < cam_c.width) & (vi >= 0) & (vi < cam_c.height)
    ui, vi, zc = ui[inb], vi[inb], Xc[inb, 2]
    out = np.full(cam_c.height * cam_c.width, np.inf)
    np.minimum.at(out, vi * cam_c.width + ui, zc)
    out[~np.isfinite(out)] = 0.0
    return out.reshape(cam_c.height, cam_c.width).astype(np.float32)


def upsample_depth(depth_m: np.ndarray, size: tuple[int, int], mode: str = "nearest",
                   edge_rel: float = 0.05) -> np.ndarray:
    """Low-res depth (same field of view) -> colour resolution ``size=(w, h)``.

    ``nearest`` copies each depth pixel. ``edge`` does the same but drops pixels next to depth
    discontinuities (relative jump > ``edge_rel``), where a nearest copy would smear foreground
    onto background.
    """
    import cv2
    w, h = size
    if depth_m.shape == (h, w):
        return depth_m.astype(np.float32)
    up = cv2.resize(depth_m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    if mode == "nearest":
        return up
    if mode != "edge":
        raise ValueError(f"unknown upsample mode {mode}")
    d = depth_m.astype(np.float32)
    mx = cv2.dilate(d, np.ones((3, 3), np.uint8))
    dd = np.where(d > 0, d, np.inf).astype(np.float32)
    mn = -cv2.dilate(-np.where(np.isfinite(dd), dd, 1e9).astype(np.float32), np.ones((3, 3), np.uint8))
    edge = (d > 0) & ((mx - mn) > edge_rel * d)
    edge_up = cv2.resize(edge.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    up[edge_up] = 0.0
    return up


def apply_confidence(depth_m: np.ndarray, conf: Optional[np.ndarray], min_conf: int) -> np.ndarray:
    """Zero out depth where confidence < ``min_conf`` (confidence is resized to the depth grid)."""
    if conf is None:
        return depth_m
    import cv2
    if conf.shape != depth_m.shape:
        conf = cv2.resize(conf.astype(np.uint8), (depth_m.shape[1], depth_m.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = depth_m.copy()
    out[conf < min_conf] = 0.0
    return out


def pair_by_timestamp(t_color: Sequence[float], t_depth: Sequence[float], max_dt: float) -> list[int]:
    """For each colour timestamp, the index of the nearest depth timestamp within ``max_dt`` (else -1)."""
    td = np.asarray(t_depth, float)
    if len(td) == 0:
        return [-1] * len(t_color)
    order = np.argsort(td)
    ts = td[order]
    out = []
    for t in t_color:
        k = int(np.searchsorted(ts, t))
        best, bdt = -1, np.inf
        for j in (k - 1, k):
            if 0 <= j < len(ts) and abs(ts[j] - t) < bdt:
                best, bdt = int(order[j]), abs(ts[j] - t)
        out.append(best if bdt <= max_dt else -1)
    return out


def depth_to_u16_mm(depth_m: np.ndarray) -> np.ndarray:
    d = np.nan_to_num(np.asarray(depth_m, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mm = np.round(d * 1000.0)
    mm[(mm < 0) | (mm > 65535)] = 0
    return mm.astype(np.uint16)


ARKIT_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])   # right-multiply an OpenGL/ARKit c2w


def quat_xyzw_to_R(q) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.asarray(q, float)).as_matrix()
