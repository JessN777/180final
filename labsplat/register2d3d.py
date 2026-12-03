"""Placing clips without depth: 2D-3D registration against triangulated base points.

The python backend does what ``colmap image_registrator`` + ``point_triangulator`` do, in rounds:

1. every unregistered clip frame collects 2D-3D correspondences through its verified matches to
   registered frames whose keypoints carry a 3D point, and is registered by PnP-RANSAC + LM when
   it has enough inliers;
2. matched keypoints between registered frames (at least one a clip frame) that have no 3D point
   yet are triangulated (two-view DLT, reprojection and cheirality checked), growing the map so
   the next round can reach frames that only overlap other clip frames.

Known poses are never changed. Works in undistorted normalised coordinates (any camera model).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from .camera import CameraModel


@dataclass
class RegFrame:
    image_id: int
    name: str
    clip: Optional[str]                    # None = known (base keyframe / placed clip)
    index: int
    cam: CameraModel
    pose: Optional[tuple[np.ndarray, np.ndarray]] = None      # w2c (R, t) once known/registered
    point_ids: Optional[np.ndarray] = None                     # per keypoint, -1 = none


@dataclass
class RegProblem:
    frames: dict[int, RegFrame]
    points: dict[int, np.ndarray]                              # point id -> xyz
    keypoints: Callable[[int], np.ndarray]
    pairs: list[tuple[int, int, np.ndarray]]
    targets: set[str]


@dataclass
class RegClipResult:
    clip: str
    status: str
    poses: dict[int, tuple[np.ndarray, np.ndarray]]
    n_frames: int
    n_placed: int
    reproj_px_median: float
    inliers_median: float
    reason: str = ""

    def stats(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "poses"}


def _pnp(X: np.ndarray, xy: np.ndarray, cam: CameraModel, px: float, iters: int, min_inl: int):
    n = cam.undistort_points(xy)
    f = 0.5 * (cam.fx + cam.fy)
    thr = px / f
    I3 = np.eye(3)
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, n, I3, None, iterationsCount=iters, reprojectionError=thr,
                                                 confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return None
    if not ok or inl is None or len(inl) < min_inl:
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(X[inl], n[inl], I3, None, rvec, tvec)
    proj, _ = cv2.projectPoints(X, rvec, tvec, I3, None)
    err = np.linalg.norm(proj.reshape(-1, 2) - n, axis=1) * f
    R = cv2.Rodrigues(rvec)[0]
    z = (X @ R.T + tvec.ravel())[:, 2]
    good = (err <= px) & (z > 0)
    if good.sum() < min_inl:
        return None
    return R, tvec.ravel().copy(), int(good.sum()), float(np.median(err[good]))


def _triangulate_pair(Ra, ta, na, Rb, tb, nb):
    """Two-view DLT for many points (normalised coords). Returns (N,3)."""
    Pa = np.hstack([Ra, ta.reshape(3, 1)])
    Pb = np.hstack([Rb, tb.reshape(3, 1)])
    X = cv2.triangulatePoints(Pa, Pb, na.T.astype(np.float64), nb.T.astype(np.float64))
    return (X[:3] / X[3]).T


def register(prob: RegProblem, px: float = 3.0, iters: int = 500, min_inliers: int = 30, rounds: int = 4,
             min_parallax_deg: float = 1.0, log=None) -> dict[int, dict]:
    """Register target frames in place (sets ``frame.pose``). Returns per-frame registration info."""
    log = log or (lambda *a, **k: None)
    fr = prob.frames
    for f in fr.values():
        if f.point_ids is None:
            f.point_ids = np.full(len(prob.keypoints(f.image_id)), -1, np.int64)
    adj = defaultdict(list)          # id -> [(other, matches self->other)]
    for a, b, m in prob.pairs:
        if a in fr and b in fr:
            adj[a].append((b, m))
            adj[b].append((a, m[:, ::-1]))
    info: dict[int, dict] = {}
    next_pid = (max(prob.points) + 1) if prob.points else 1
    for rnd in range(rounds):
        new = 0
        for t in sorted((i for i, f in fr.items() if f.clip in prob.targets and f.pose is None),
                        key=lambda i: fr[i].name):
            kp_t = prob.keypoints(t)
            votes: dict[int, int] = {}
            for o, m in adj[t]:
                fo = fr[o]
                if fo.pose is None:
                    continue
                pid = fo.point_ids[m[:, 1]]
                sel = pid >= 0
                for kt, p in zip(m[sel, 0], pid[sel]):
                    if p in prob.points:
                        votes.setdefault(int(kt), int(p))
            if len(votes) < min_inliers:
                continue
            kts = np.fromiter(votes.keys(), int)
            X = np.stack([prob.points[votes[k]] for k in kts])
            res = _pnp(X, kp_t[kts].astype(np.float64), fr[t].cam, px, iters, min_inliers)
            if res is None:
                continue
            R, tt, n_inl, err = res
            fr[t].pose = (R, tt)
            info[t] = {"round": rnd, "inliers": n_inl, "reproj_px": err}
            new += 1
        # grow the map: triangulate matches between registered frames that involve a clip frame
        added = 0
        for a, b, m in prob.pairs:
            fa, fb = fr.get(a), fr.get(b)
            if fa is None or fb is None or fa.pose is None or fb.pose is None:
                continue
            if fa.clip not in prob.targets and fb.clip not in prob.targets:
                continue
            free = (fa.point_ids[m[:, 0]] < 0) & (fb.point_ids[m[:, 1]] < 0)
            if free.sum() < 8:
                continue
            mm = m[free]
            na = fa.cam.undistort_points(prob.keypoints(a)[mm[:, 0]].astype(np.float64))
            nb = fb.cam.undistort_points(prob.keypoints(b)[mm[:, 1]].astype(np.float64))
            (Ra, ta), (Rb, tb) = fa.pose, fb.pose
            X = _triangulate_pair(Ra, ta, na, Rb, tb, nb)
            Xa, Xb = X @ Ra.T + ta, X @ Rb.T + tb
            ok = (Xa[:, 2] > 0) & (Xb[:, 2] > 0)
            ea = np.linalg.norm(Xa[:, :2] / Xa[:, 2:3] - na, axis=1) * fa.cam.fx
            eb = np.linalg.norm(Xb[:, :2] / Xb[:, 2:3] - nb, axis=1) * fb.cam.fx
            ca, cb = -Ra.T @ ta, -Rb.T @ tb
            ra, rb = X - ca, X - cb
            cosang = np.sum(ra * rb, 1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1) + 1e-12)
            par = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
            ok &= (ea <= px) & (eb <= px) & (par >= min_parallax_deg)
            for (ia, ib), Xi in zip(mm[ok], X[ok]):
                prob.points[next_pid] = Xi
                fa.point_ids[ia] = next_pid
                fb.point_ids[ib] = next_pid
                next_pid += 1
                added += 1
        log("round", round=rnd, registered=new, triangulated=added)
        if new == 0 and added == 0:
            break
    return info


def classify(prob: RegProblem, info: dict[int, dict], pc, ) -> dict[str, RegClipResult]:
    out = {}
    for c in sorted(prob.targets):
        ids = [i for i, f in prob.frames.items() if f.clip == c]
        poses = {i: prob.frames[i].pose for i in ids if prob.frames[i].pose is not None}
        errs = [info[i]["reproj_px"] for i in poses if i in info]
        inl = [info[i]["inliers"] for i in poses if i in info]
        med_err = float(np.median(errs)) if errs else float("nan")
        frac = len(poses) / max(1, len(ids))
        if not poses:
            status, reason = "failed", "no frame could be registered against the map"
        elif len(poses) >= pc.accept_min_anchored and frac >= pc.reg_min_frac and med_err <= pc.reg_max_reproj_px:
            status, reason = "aligned", ""
        else:
            status = "roughly_aligned"
            reason = (f"registered {len(poses)}/{len(ids)} (need {pc.reg_min_frac:.0%} and >= {pc.accept_min_anchored}), "
                      f"median reprojection {med_err:.2f} px (need <= {pc.reg_max_reproj_px})")
        out[c] = RegClipResult(c, status, poses, len(ids), len(poses), med_err,
                               float(np.median(inl)) if inl else 0.0, reason)
    return out
