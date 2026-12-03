"""Any-camera support: undistortion, scale sources (each within 1 %), unscaled maps, no-depth placement,
unknown intrinsics through the base stage."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from labsplat.camera import CameraModel
from labsplat.colmap_io import Camera, Image, Model, read_model, write_binary
from labsplat.config import PlaceCfg, load_config
from labsplat.geometry import Sim3, rotmat_to_qvec, rot_angle_between_deg
from labsplat.recording import Recording
from labsplat import scale as S
from tests import synth
from tests.conftest import random_rotation
from tests.test_base_stage import make_fake_colmap


# ------------------------------------------------------------------ undistortion ----

@pytest.mark.parametrize("cam", [
    CameraModel("OPENCV", 640, 480, [500, 505, 321, 238, -0.28, 0.09, 0.001, -0.0005]),
    CameraModel("OPENCV_FISHEYE", 640, 480, [260, 260, 320, 240, 0.05, -0.01, 0.002, -0.0004]),
    CameraModel("SIMPLE_RADIAL", 640, 480, [480, 320, 240, -0.12]),
])
def test_undistortion_roundtrip(cam):
    rng = np.random.default_rng(0)
    Xc = np.c_[rng.uniform(-0.8, 0.8, (300, 2)), np.ones(300)] * rng.uniform(1, 5, (300, 1))
    uv = cam.project(Xc)
    inside = (uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 480)
    n = cam.undistort_points(uv[inside])
    assert np.abs(n - Xc[inside, :2] / Xc[inside, 2:3]).max() < 1e-7
    back = cam.unproject(uv[inside], Xc[inside, 2])
    assert np.abs(back - Xc[inside]).max() < 1e-6
    # image remap: an undistorted pinhole view built from the maps puts points where a pinhole projects them
    K_new = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1.0]])
    mx, my = cam.undistort_maps(K_new, (640, 480))
    p = np.array([[0.1, -0.05, 1.0]])
    u_new = (K_new @ p[0])[:2] / p[0, 2]
    src = cam.project(p)[0]
    got = np.array([mx[int(u_new[1]), int(u_new[0])], my[int(u_new[1]), int(u_new[0])]])
    assert np.linalg.norm(got - src) < 1.5   # integer sampling of the map


# ------------------------------------------------------------------ scale sources ----

W, H = 640, 480
F = 500.0


def _model_from_poses(poses, s_true, rng, names=None):
    """COLMAP-like model in a random gauge where 1 unit = s_true metres."""
    m = Model()
    m.cameras[1] = Camera(1, "PINHOLE", W, H, np.array([F, F, W / 2, H / 2]))
    for i, (R, t) in enumerate(poses):
        m.images[i + 1] = Image(i + 1, rotmat_to_qvec(R), np.asarray(t, float), 1, names[i] if names else f"{i:06d}.jpg")
    gauge = Sim3(1 / s_true, random_rotation(rng), rng.normal(size=3))
    m.apply_sim3(gauge)
    return m


def _cam_line_poses(n=6):
    # cameras on a 1.2 m line, all looking roughly at the origin + 2 m
    out = []
    for i in range(n):
        C = np.array([-0.6 + 1.2 * i / (n - 1), 0.05 * i, 0.0])
        yaw = np.arctan2(-C[0], 2.0)
        out.append(synth.pose_from_center(synth.look_rotation(yaw), C))
    return out


def test_scale_from_device_poses(tmp_path, rng):
    poses = _cam_line_poses(20)
    rec_dir = tmp_path / "rec"
    synth.write_recording(rec_dir, [np.zeros((synth.H, synth.W), np.uint16)] * 20)
    c2w = {}
    for i, (R, t) in enumerate(poses):
        T = np.eye(4)
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ t + rng.normal(size=3) * 0.003          # 3 mm tracking noise
        c2w[str(i)] = T.tolist()
    (rec_dir / "poses.json").write_text(json.dumps({"convention": "c2w_opencv_metres", "poses": c2w}))
    m = _model_from_poses(poses, 3.7, rng)
    est = S.from_device_poses(m, Recording(rec_dir), min_n=10)
    assert est.method == "device_poses" and est.metric
    assert abs(est.scale - 3.7) / 3.7 < 0.01


def _marker_scene(tmp_path, poses, size_m=0.3, mid=7):
    """Render an ArUco marker (plane z = 2 m, facing the cameras) into every image."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    mk = cv2.aruco.generateImageMarker(d, mid, 240)
    canvas = np.full((360, 360), 255, np.uint8)            # white quiet zone around the marker
    canvas[60:300, 60:300] = mk
    half = size_m / 2 * 360 / 240                          # canvas half-size in metres
    Cw = np.array([[-half, -half, 2.0], [half, -half, 2.0], [half, half, 2.0], [-half, half, 2.0]])
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    colors = []
    for R, t in poses:
        Xc = Cw @ R.T + t
        uv = (Xc @ K.T)[:, :2] / Xc[:, 2:3]
        Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [360, 0], [360, 360], [0, 360]]), np.float32(uv))
        img = cv2.warpPerspective(canvas, Hm, (W, H), borderValue=110)
        colors.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    rec_dir = tmp_path / "rec"
    (rec_dir / "color").mkdir(parents=True)
    for i, c in enumerate(colors):
        cv2.imwrite(str(rec_dir / "color" / f"{i:06d}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 98])
    (rec_dir / "intrinsics.json").write_text(json.dumps({"intrinsics_color": {"fx": F, "fy": F, "cx": W / 2, "cy": H / 2},
                                                         "width": W, "height": H, "frames": len(poses)}))
    return Recording(rec_dir)


def test_scale_from_marker(tmp_path, rng):
    poses = _cam_line_poses(6)
    rec = _marker_scene(tmp_path, poses)
    m = _model_from_poses(poses, 0.42, rng)
    est = S.from_marker(m, rec, size_m=0.3, dict_name="DICT_4X4_50")
    assert est is not None and est.method == "marker" and est.details["markers"] == [7]
    assert abs(est.scale - 0.42) / 0.42 < 0.01, est


def test_scale_from_user_distance(rng):
    poses = _cam_line_poses(4)
    A, B = np.array([0.4, 0.1, 2.5]), np.array([-0.3, -0.2, 3.1])
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])

    def px(X, R, t):
        x = K @ (R @ X + t)
        return x[:2] / x[2]
    ud = {"a": [[f"{i:06d}.jpg", *px(A, *poses[i])] for i in (0, 3)],
          "b": [[f"{i:06d}.jpg", *px(B, *poses[i])] for i in (1, 2, 3)],
          "metres": float(np.linalg.norm(A - B))}
    m = _model_from_poses(poses, 1.9, rng)
    est = S.from_user_distance(m, ud)
    assert abs(est.scale - 1.9) / 1.9 < 0.01


def test_unscaled_fallback_and_relative_thresholds(rng):
    poses = _cam_line_poses(5)
    m = _model_from_poses(poses, 1.0, rng)
    m.points3D.clear()
    est = S.unscaled(m, assumed_median_depth_m=2.5)
    assert not est.metric and "NO REAL-WORLD SCALE" in est.details["warning"]
    assert est.scale > 0


# ------------------------------------------------------------------ base stage: unknown camera, no depth ----

def _images_recording(tmp_path, rng, with_poses=False, distortion=False):
    """Native-format recording without depth; optionally device poses and a distorted known camera."""
    pts = synth.room_points(rng, 4000)
    n = 40
    poses = synth.walk_poses(n, yaw_span=1.5 * np.pi)
    obs = []
    for R, t in poses:
        idx, xy, z = synth.visible(pts, R, t, rng, max_kp=300)
        obs.append((idx, xy))
    rec = tmp_path / "phone_walk"
    (rec / "color").mkdir(parents=True)
    for i in range(n):
        cv2.imwrite(str(rec / "color" / f"{i:06d}.jpg"), np.full((synth.H, synth.W, 3), 90, np.uint8))
    cam = (CameraModel("OPENCV", synth.W, synth.H, [synth.FX, synth.FY, synth.CX, synth.CY, -0.1, 0.01, 0, 0])
           if distortion else CameraModel.prior("SIMPLE_RADIAL", synth.W, synth.H, 250.0))
    meta = {"intrinsics_color": {"fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy}, "width": synth.W,
            "height": synth.H, "frames": n, "cameras": {"0": cam.to_dict()}, "ordered": True,
            "source": {"adapter": "test"}}
    (rec / "intrinsics.json").write_text(json.dumps(meta))
    if with_poses:
        c2w = {}
        for i, (R, t) in enumerate(poses):
            T = np.eye(4)
            T[:3, :3] = R.T
            T[:3, 3] = -R.T @ t
            c2w[str(i)] = T.tolist()
        (rec / "poses.json").write_text(json.dumps({"convention": "c2w_opencv_metres", "poses": c2w}))
    model = synth.build_model(pts, poses, obs)
    if distortion:
        model.cameras[1] = Camera(1, "OPENCV", synth.W, synth.H, cam.params.copy())
    else:
        model.cameras[1] = Camera(1, "SIMPLE_RADIAL", synth.W, synth.H, np.array([synth.FX, synth.CX, synth.CY, 0.0]))
    model.apply_sim3(Sim3(0.25, random_rotation(rng), rng.normal(size=3)))   # 1 unit = 4 m
    return rec, model


def _run_base(tmp_path, rec, model, monkeypatch, extra=()):
    from labsplat.stages.base import run_base
    gm = tmp_path / "fake_glomap"
    write_binary(model, gm / "0")
    monkeypatch.setenv("FAKE_GLOBAL_MODELS", str(gm))
    monkeypatch.setenv("FAKE_COLMAP_LOG", str(tmp_path / "colmap.log"))
    fake = make_fake_colmap(tmp_path)
    vocab = tmp_path / "vocab.bin"
    vocab.write_text("x")
    cfg = load_config(None, [f"workspace={tmp_path / 'ws'}", f"colmap.bin={fake}", f"colmap.global_bin={fake}",
                             f"colmap.vocab_tree={vocab}", *extra])
    run_dir = cfg.runs_dir / "base_t"
    run_base(cfg, str(rec), run_dir)
    return run_dir, (tmp_path / "colmap.log").read_text()


def test_base_unknown_intrinsics_device_pose_scale(tmp_path, rng, monkeypatch):
    rec, model = _images_recording(tmp_path, rng, with_poses=True)
    run_dir, log = _run_base(tmp_path, rec, model, monkeypatch)
    assert "--ImageReader.camera_model SIMPLE_RADIAL" in log
    assert "--GlobalMapper.ba_refine_focal_length 1" in log            # unknown camera -> refine
    st = json.loads((run_dir / "base_stats.json").read_text())
    assert st["metric"] and st["scale"]["method"] == "device_poses"
    assert abs(st["scale"]["scale"] - 4.0) / 4.0 < 0.01


def test_base_no_scale_source_stays_unscaled(tmp_path, rng, monkeypatch):
    rec, model = _images_recording(tmp_path, rng)
    run_dir, _ = _run_base(tmp_path, rec, model, monkeypatch)
    st = json.loads((run_dir / "base_stats.json").read_text())
    assert not st["metric"] and st["scale"]["method"] == "none"
    assert "WARNING" in (run_dir / "STATUS").read_text()
    m = read_model(run_dir / "sparse" / "metric")
    raw = read_model(run_dir / "sparse" / "raw")
    a, b = m.sorted_images()[0], raw.sorted_images()[0]
    assert np.allclose(a.center, b.center)                               # not rescaled
    meta = json.loads((run_dir / "ns_data" / "labsplat_meta.json").read_text())
    assert meta["metric"] is False


def test_base_distorted_camera_is_undistorted(tmp_path, rng, monkeypatch):
    rec, model = _images_recording(tmp_path, rng, with_poses=True, distortion=True)
    run_dir, log = _run_base(tmp_path, rec, model, monkeypatch)
    assert "image_undistorter" in log
    tj = json.loads((run_dir / "ns_data" / "transforms.json").read_text())
    assert tj["k1"] == 0.0 and tj["fl_x"] == pytest.approx(synth.FX)      # pinhole after undistortion
    meta = json.loads((run_dir / "ns_data" / "labsplat_meta.json").read_text())
    assert meta["undistorted"] and next(iter(meta["cameras_raw"].values()))["model"] == "OPENCV"
    assert (run_dir / "ns_data" / "images").resolve() == (run_dir / "undistorted" / "images").resolve()


def test_unordered_photos_choose_exhaustive(tmp_path, rng, monkeypatch):
    rec, model = _images_recording(tmp_path, rng, with_poses=True)
    meta = json.loads((rec / "intrinsics.json").read_text())
    meta["ordered"] = False
    (rec / "intrinsics.json").write_text(json.dumps(meta))
    _, log = _run_base(tmp_path, rec, model, monkeypatch)
    assert "exhaustive_matcher" in log and "sequential_matcher" not in log


# ------------------------------------------------------------------ no-depth placement ----

def _reg_problem(rng, noise=0.3):
    from labsplat.register2d3d import RegFrame, RegProblem
    pts = synth.room_points(rng, 9000)
    cam = CameraModel("OPENCV", synth.W, synth.H, [synth.FX, synth.FY, synth.CX, synth.CY, -0.05, 0.01, 0, 0])
    frames, kps, vis, truth = {}, {}, {}, {}
    iid = 0

    def add(name, clip, idx, R, t, known):
        nonlocal iid
        iid += 1
        p_idx, _, _ = synth.visible(pts, R, t, rng, max_kp=500)
        Xc = pts[p_idx] @ R.T + t
        xy = cam.project(Xc) + rng.normal(size=(len(p_idx), 2)) * noise   # distorted pixels
        kps[iid], vis[iid], truth[iid] = xy, p_idx, (R, t)
        frames[iid] = RegFrame(iid, name, clip, idx, cam, (R, t) if known else None,
                               (p_idx + 1).astype(np.int64) if known else None)
    for k, (R, t) in enumerate(synth.walk_poses(12, radius=2.0)):
        add(f"kf_{k:06d}.jpg", None, k, R, t, True)
    C = np.array([0.6, 0.2, -0.4])
    for i in range(20):                       # pure pan, no depth
        add(f"cl_P_{i:06d}.jpg", "P", i, *synth.pose_from_center(synth.look_rotation(-0.6 + 0.05 * i), C), False)
    pairs = []
    ids = sorted(frames)
    for a in ids:
        for b in ids:
            if b > a:
                _, ia, ib = np.intersect1d(vis[a], vis[b], return_indices=True)
                if len(ia) >= 20:
                    pairs.append((a, b, np.stack([ia, ib], 1)))
    points = {i + 1: pts[i] for i in range(len(pts))}
    return RegProblem(frames, points, lambda i: kps[i], pairs, {"P"}), truth


def test_no_depth_registration_pure_pan(rng):
    from labsplat.register2d3d import classify, register
    prob, truth = _reg_problem(rng)
    pc = PlaceCfg()
    info = register(prob, pc.pnp_px, pc.pnp_iters, pc.reg_min_inliers, pc.reg_rounds)
    res = classify(prob, info, pc)["P"]
    assert res.status == "aligned", res.reason
    assert res.n_placed == 20
    dc = [np.linalg.norm(-R.T @ t - (-truth[f][0].T @ truth[f][1])) for f, (R, t) in res.poses.items()]
    dr = [rot_angle_between_deg(R, truth[f][0]) for f, (R, t) in res.poses.items()]
    assert np.median(dc) < 0.01 and np.median(dr) < 0.2
    assert res.reproj_px_median < 1.0
