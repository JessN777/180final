"""Distorted RGB-D camera: depth must be lifted through the same camera model as colour.

Depth stays on the RAW colour grid and every lift (scale check, stage-4 PnP, seed points) goes
through the raw camera model with its distortion; only training/QC use undistorted images, and
QC warps depth onto that grid. Each test also shows that ignoring the distortion gives a clearly
wrong answer, so the tests would catch a mismatch.
"""
import json

import numpy as np
import pytest

from labsplat.camera import CameraModel
from labsplat.config import PlaceCfg
from labsplat.depth_place import Frame, PlaceProblem, compare_poses, depth_seed_points, place
from labsplat.depth_scale import metric_scale
from labsplat.geometry import Sim3
from labsplat.recording import Recording
from tests import synth
from tests.conftest import random_rotation

W, H = 320, 240
CAM = CameraModel("OPENCV", W, H, [200.0, 200.0, 160.0, 120.0, -0.30, 0.10, 0.002, -0.001])   # strong barrel
PINHOLE_WRONG = CameraModel.pinhole(200.0, 200.0, 160.0, 120.0, W, H)


def visible_distorted(pts, R, t, rng, max_kp=500, noise=0.2):
    Xc = pts @ R.T + t
    ok = (Xc[:, 2] > 0.2) & (Xc[:, 2] < 12)
    idx = np.nonzero(ok)[0]
    uv = CAM.project(Xc[idx])
    inb = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    idx, uv, z = idx[inb], uv[inb], Xc[idx[inb], 2]
    order = np.argsort(z)
    seen, keep = set(), []
    for k in order:
        key = (int(uv[k, 0]), int(uv[k, 1]))
        if key not in seen:
            seen.add(key)
            keep.append(k)
    keep = np.array(keep)
    if len(keep) > max_kp:
        keep = rng.choice(keep, max_kp, replace=False)
    xy = np.clip(uv[keep] + rng.normal(size=(len(keep), 2)) * noise, 0, [W - 1e-3, H - 1e-3])
    depth = np.zeros((H, W), np.float32)
    depth[np.floor(xy[:, 1]).astype(int), np.floor(xy[:, 0]).astype(int)] = z[keep]   # raw grid, z along axis
    return idx[keep], xy, depth


def make_problem(rng, cam_for_lift):
    pts = synth.room_points(rng, 9000)
    frames, kps, vis, truth = {}, {}, {}, {}
    iid = 0

    def add(name, clip, idx, R, t, known):
        nonlocal iid
        iid += 1
        p, xy, d = visible_distorted(pts, R, t, rng)
        frames[iid] = Frame(iid, name, clip, idx, cam_for_lift, lambda k, d=d: d, known=(R, t) if known else None)
        kps[iid], vis[iid], truth[iid] = xy, p, (R, t)
    for k, (R, t) in enumerate(synth.walk_poses(12, radius=2.0)):
        add(f"kf_{k:06d}.jpg", None, k, R, t, True)
    C = np.array([0.6, 0.2, -0.4])
    for i in range(20):
        add(f"cl_A_{i:06d}.jpg", "A", i, *synth.pose_from_center(synth.look_rotation(-0.6 + 0.05 * i), C), False)
    pairs = []
    ids = sorted(frames)
    for a in ids:
        for b in ids:
            if b > a:
                _, ia, ib = np.intersect1d(vis[a], vis[b], return_indices=True)
                if len(ia) >= 20:
                    pairs.append((a, b, np.stack([ia, ib], 1)))
    return PlaceProblem(frames, lambda i: kps[i], pairs, {"A"}), truth, pts


def _err(prob, res, truth):
    r = res.clips["A"]
    return compare_poses({prob.frames[f].name: p for f, p in r.poses.items()},
                         {prob.frames[f].name: truth[f] for f in r.poses})


def test_stage4_pnp_with_distorted_rgbd():
    good_prob, truth, _ = make_problem(np.random.default_rng(7), CAM)
    good = _err(good_prob, place(good_prob, PlaceCfg()), truth)
    assert good["centre_cm_median"] < 1.0 and good["rot_deg_median"] < 0.2, good
    bad_prob, truth_b, _ = make_problem(np.random.default_rng(7), PINHOLE_WRONG)
    bad_res = place(bad_prob, PlaceCfg())
    bad = _err(bad_prob, bad_res, truth_b) if bad_res.clips["A"].poses else {"centre_cm_median": np.inf}
    assert bad.get("centre_cm_median", np.inf) > 5 * good["centre_cm_median"]   # ignoring distortion is caught


def test_seed_points_with_distorted_rgbd():
    prob, truth, _ = make_problem(np.random.default_rng(3), CAM)
    poses = {f: truth[f] for f, fr in prob.frames.items() if fr.clip == "A"}
    P, _ = depth_seed_points(poses, prob.frames, lambda fr: None, every=1, stride=1, voxel=0.005)
    half = np.array([4.0, 1.5, 3.0])
    d_good = np.median(np.min(np.abs(np.abs(P) - half), axis=1))
    for f in prob.frames.values():
        f.K = PINHOLE_WRONG
    Pb, _ = depth_seed_points(poses, prob.frames, lambda fr: None, every=1, stride=1, voxel=0.005)
    d_bad = np.median(np.min(np.abs(np.abs(Pb) - half), axis=1))
    assert d_good < 0.005 and d_bad > 3 * d_good


def test_scale_check_with_distorted_rgbd(tmp_path):
    """The depth ratio uses the model depth of each 3D point and the sensor depth at the keypoint's raw
    pixel, so it is exact on the raw grid whatever the distortion."""
    rng = np.random.default_rng(5)
    pts = synth.room_points(rng, 5000)
    poses = synth.walk_poses(25, yaw_span=np.pi)
    obs, depths = [], []
    for R, t in poses:
        p, xy, d = visible_distorted(pts, R, t, rng, noise=0.0)
        obs.append((p, xy))
        depths.append(np.round(d * 1000).astype(np.uint16))
    synth.write_recording(tmp_path / "rec", depths)
    meta = json.loads((tmp_path / "rec" / "intrinsics.json").read_text())
    meta["cameras"] = {"0": CAM.to_dict()}
    (tmp_path / "rec" / "intrinsics.json").write_text(json.dumps(meta))
    model = synth.build_model(pts, poses, obs)
    model.apply_sim3(Sim3(1 / 2.2, random_rotation(rng), rng.normal(size=3)))
    res = metric_scale(model, Recording(tmp_path / "rec"))
    assert abs(res.scale - 2.2) / 2.2 < 3e-3 and res.rel_mad < 5e-3


def test_qc_warps_depth_onto_undistorted_grid(tmp_path):
    """QC compares rendered depth (undistorted pinhole grid) with sensor depth warped from the raw grid."""
    from labsplat.stages.qc import FrameSource
    # a tilted plane seen by the distorted camera, dense depth on the raw grid
    n, d0 = np.array([0.2, -0.1, 1.0]), 2.0
    n = n / np.linalg.norm(n)
    v, u = np.mgrid[0:H, 0:W]
    rays = CAM.undistort_points(np.stack([u.ravel() + 0.5, v.ravel() + 0.5], 1))
    rays = np.c_[rays, np.ones(len(rays))]
    z_raw = (d0 / (rays @ n)).reshape(H, W).astype(np.float32)
    rec_dir = tmp_path / "rec"
    synth.write_recording(rec_dir, [np.round(z_raw * 1000).astype(np.uint16)])
    K_new = np.array([[180.0, 0, 160], [0, 180.0, 120], [0, 0, 1]])
    ds = tmp_path / "ns"
    ds.mkdir()
    (ds / "transforms.json").write_text(json.dumps({"fl_x": 180.0, "fl_y": 180.0, "cx": 160.0, "cy": 120.0,
                                                    "w": W, "h": H, "frames": [{"file_path": "images/000000.jpg",
                                                                                "transform_matrix": np.eye(4).tolist()}]}))
    meta = {"undistorted": True, "cameras_raw": {"000000.jpg": CAM.to_dict()}}
    src = FrameSource(Recording(rec_dir), 0, ds, meta, True)
    warped = src.depth("images/000000.jpg")
    # expected depth on the undistorted pinhole grid
    rays_p = np.c_[(u.ravel() + 0.5 - 160) / 180.0, (v.ravel() + 0.5 - 120) / 180.0, np.ones(u.size)]
    z_pin = (d0 / (rays_p @ n)).reshape(H, W)
    ok = warped > 0
    assert ok.mean() > 0.8
    rel = np.abs(warped[ok] - z_pin[ok]) / z_pin[ok]
    assert np.median(rel) < 0.003
    # without the warp (raw depth used as-is on the undistorted grid) the error is much larger
    raw_rel = np.abs(z_raw[ok] - z_pin[ok]) / z_pin[ok]
    assert np.median(raw_rel) > 5 * np.median(rel)
