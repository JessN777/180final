"""One synthetic fixture per input adapter (built in the test; no data files committed)."""
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from labsplat.adapters import BY_NAME, InputOptions, detect, find_sources
from labsplat.camera import CameraModel
from labsplat.recording import resolve_recording, resolve_recordings

W, H = 64, 48


def _img(seed, w=W, h=H, sharp=True):
    rng = np.random.default_rng(seed)
    im = (rng.uniform(0, 255, (h, w, 3))).astype(np.uint8)
    if not sharp:
        im = cv2.GaussianBlur(im, (15, 15), 6)
    return im


def _ws(tmp_path):
    return tmp_path / "ws" / "recordings"


# ---------------------------------------------------------------- native ---

def test_native_read_in_place(tmp_path):
    from tests import synth
    synth.write_recording(tmp_path / "walkthrough_1", [np.zeros((synth.H, synth.W), np.uint16)] * 3)
    assert detect(tmp_path / "walkthrough_1").name == "native"
    rec = resolve_recording(tmp_path / "walkthrough_1", _ws(tmp_path))
    assert rec.root == tmp_path / "walkthrough_1"          # nothing copied
    assert rec.intrinsics_known and rec.primary_camera.model == "PINHOLE"
    assert rec.depth_paired == "index" and rec.ordered


# ---------------------------------------------------------------- images ---

def _save_exif(path, arr, make="PhoneCo", model="P1", f35=None, orientation=1):
    from PIL import Image
    im = Image.fromarray(arr)
    ex = Image.Exif()
    ex[271] = make
    ex[272] = model
    ex[274] = orientation
    if f35 is not None:
        ex.get_ifd(0x8769)[41989] = f35
    im.save(path, exif=ex, quality=95)


def test_images_exif_focal_rotation_and_groups(tmp_path):
    d = tmp_path / "photos"
    d.mkdir()
    for i in range(3):
        _save_exif(d / f"a{i}.jpg", _img(i), f35=26, orientation=6)       # rotated 90 deg
    for i in range(2):
        _save_exif(d / f"b{i}.jpg", _img(10 + i, 80, 60), make="DslrCo", model="D9")  # no focal in EXIF
    assert detect(d).name == "images"
    rec = resolve_recording(d, _ws(tmp_path))
    assert len(rec.color_frames()) == 5 and not rec.ordered and not rec.intrinsics_known
    assert len(rec.cameras) == 2
    phone = [c for c in rec.cameras.values() if c.meta.get("focal_source") == "exif_35mm"][0]
    assert (phone.width, phone.height) == (H, W)                            # EXIF rotation applied
    assert phone.fx == pytest.approx(26 / 36 * W)
    assert phone.model == "SIMPLE_RADIAL" and not phone.known
    dslr = [c for c in rec.cameras.values() if c is not phone][0]
    assert dslr.fx == pytest.approx(0.5 * 80 / np.tan(np.radians(65) / 2))  # default FOV prior
    im = cv2.imread(str(rec.color_frames()[0]))
    assert im.shape[:2] in ((W, H), (60, 80))


# ---------------------------------------------------------------- video ----

def _write_video(path, frames, fps=12):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frames[0].shape[1], frames[0].shape[0]))
    for f in frames:
        vw.write(f)
    vw.release()


def test_video_sharpest_and_dedup(tmp_path):
    frames = []
    for k in range(4):          # 4 windows of 3: blurry, SHARP, blurry
        base = _img(100 + k, 160, 120)
        frames += [cv2.GaussianBlur(base, (21, 21), 8), base, cv2.GaussianBlur(base, (21, 21), 8)]
    frames += [frames[-2]] * 3  # a still camera: duplicates of the last sharp frame
    _write_video(tmp_path / "walk.mp4", frames, fps=12)
    opts = InputOptions(video_fps=4.0, video_sharpest_of=3)       # extract 12 fps = every frame
    rec = resolve_recording(tmp_path / "walk.mp4", _ws(tmp_path), opts=opts)
    assert detect(tmp_path / "walk.mp4").name == "video"
    assert len(rec.color_frames()) == 4                            # one per window, duplicate window dropped
    for p in rec.color_frames():
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        assert cv2.Laplacian(g, cv2.CV_64F).var() > 300            # the sharp frames were kept
    assert rec.meta["video"]["kept"] == 4 and rec.ordered and not rec.has_depth


# ---------------------------------------------------------------- generic RGB-D (TUM) ----

def test_generic_rgbd_tum_timestamps_units_poses(tmp_path):
    d = tmp_path / "tum_seq"
    (d / "rgb").mkdir(parents=True)
    (d / "depth").mkdir()
    rgb_lines, dep_lines, gt_lines = [], [], []
    for i in range(5):
        t = 100.0 + i * 0.1
        cv2.imwrite(str(d / "rgb" / f"{t:.6f}.png"), _img(i))
        td = t + 0.007                                   # depth stamped 7 ms later
        dep = np.full((H, W), 5000 * (1.0 + i * 0.1), np.uint16)   # TUM: 5000 units per metre
        cv2.imwrite(str(d / "depth" / f"{td:.6f}.png"), dep)
        rgb_lines.append(f"{t:.6f} rgb/{t:.6f}.png")
        dep_lines.append(f"{td:.6f} depth/{td:.6f}.png")
        gt_lines.append(f"{t:.6f} {i * 0.1} 0 0 0 0 0 1")
    (d / "rgb.txt").write_text("# color\n" + "\n".join(rgb_lines))
    (d / "depth.txt").write_text("# depth\n" + "\n".join(dep_lines))
    (d / "groundtruth.txt").write_text("\n".join(gt_lines))
    (d / "camera.yaml").write_text("fx: 50.0\nfy: 51.0\ncx: 32.0\ncy: 24.0\n")
    assert detect(d).name == "generic_rgbd"
    rec = resolve_recording(d, _ws(tmp_path))
    assert rec.depth_paired == "timestamp" and rec.intrinsics_known
    assert rec.primary_camera.fx == 50.0 and rec.primary_camera.fy == 51.0
    for i in range(5):
        assert np.median(rec.load_depth_m(i)) == pytest.approx(1.0 + i * 0.1, abs=1e-3)
    poses = rec.device_poses()
    assert len(poses) == 5 and poses[3][0, 3] == pytest.approx(0.3)


def test_generic_rgbd_depth_reprojection(tmp_path):
    """Depth from a separate depth camera with known extrinsics lands on the colour grid (<= 0.5 px)."""
    from labsplat.depthtools import reproject_depth
    cam_c = CameraModel.pinhole(300, 300, 160, 120, 320, 240)
    cam_d = CameraModel.pinhole(200, 200, 80, 60, 160, 120)
    T_cd = np.eye(4)
    T_cd[:3, 3] = [0.05, 0.0, 0.0]                      # 5 cm baseline
    # a fronto-parallel plane at z = 2 m in colour coordinates, seen by the depth camera
    v, u = np.mgrid[0:120, 0:160]
    Xd = cam_d.unproject(np.stack([u.ravel() + 0.5, v.ravel() + 0.5], 1), np.full(u.size, 2.0))
    depth_d = Xd[:, 2].reshape(120, 160).astype(np.float32)
    out = reproject_depth(depth_d, cam_d, cam_c, T_cd)
    valid = out > 0
    assert valid.mean() > 0.2          # half-resolution depth covers ~1/4 of colour pixels
    assert np.allclose(out[valid], 2.0, atol=1e-5)
    # a single marked point lands within 0.5 px of where the colour camera sees it
    Xc = np.array([[0.3, -0.2, 1.5]])
    Xd_pt = Xc - T_cd[:3, 3]
    uv_d = cam_d.project(Xd_pt)[0]
    sparse = np.zeros((120, 160), np.float32)
    sparse[int(uv_d[1]), int(uv_d[0])] = 1.5
    # the stored depth pixel centre unprojects to (nearly) the same 3D point
    hit = np.argwhere(reproject_depth(sparse, cam_d, cam_c, T_cd) > 0)[0]
    uv_true = cam_c.project(Xc)[0]
    pix_c = cam_d.unproject(np.array([[int(uv_d[0]) + 0.5, int(uv_d[1]) + 0.5]]), [1.5]) + T_cd[:3, 3]
    uv_c = cam_c.project(pix_c)[0]
    assert np.all(np.abs((hit[::-1] + 0.5) - uv_c) <= 0.5 + 1e-9)
    assert np.linalg.norm(uv_c - uv_true) < 2.0          # error only from depth-pixel quantisation


# ---------------------------------------------------------------- Record3D ----

@pytest.fixture
def fake_lzfse(monkeypatch):
    mod = types.ModuleType("liblzfse")
    mod.decompress = lambda b: b                      # stored uncompressed in the test
    monkeypatch.setitem(sys.modules, "liblzfse", mod)


def test_record3d(tmp_path, fake_lzfse):
    d = tmp_path / "r3d"
    (d / "rgbd").mkdir(parents=True)
    K = np.array([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]])
    poses = []
    for i in range(3):
        cv2.imwrite(str(d / "rgbd" / f"{i}.jpg"), _img(i))
        (d / "rgbd" / f"{i}.depth").write_bytes(np.full((12, 16), 1.5 + i, np.float32).tobytes())
        conf = np.full((12, 16), 2, np.uint8)
        conf[0, 0] = 0
        (d / "rgbd" / f"{i}.conf").write_bytes(conf.tobytes())
        poses.append([0, 0, 0, 1, 0.1 * i, 0, 0])
    (d / "metadata").write_text(json.dumps({"w": W, "h": H, "dw": 16, "dh": 12, "K": K.T.ravel().tolist(),
                                            "fps": 30, "poses": poses}))
    assert detect(d).name == "record3d"
    rec = resolve_recording(d, _ws(tmp_path))
    assert rec.primary_camera.fx == 60.0 and rec.depth_paired == "aligned"
    dm = rec.load_depth_m(2)
    assert dm.shape == (H, W) and np.median(dm) == pytest.approx(3.5, abs=1e-3)
    assert (dm[:4, :4] == 0).all()                     # low-confidence pixel dropped (4x4 after upsampling)
    p = rec.device_poses()[1]
    assert p[0, 3] == pytest.approx(0.1) and p[1, 1] == pytest.approx(-1.0)   # ARKit -> OpenCV axes


# ---------------------------------------------------------------- Polycam ----

def test_polycam(tmp_path):
    kf = tmp_path / "poly" / "keyframes"
    for sub in ("images", "cameras", "depth", "confidence"):
        (kf / sub).mkdir(parents=True)
    for i, ts in enumerate([1000, 1033, 1066]):
        cv2.imwrite(str(kf / "images" / f"{ts}.jpg"), _img(i))
        cv2.imwrite(str(kf / "depth" / f"{ts}.png"), np.full((12, 16), 2000, np.uint16))
        cv2.imwrite(str(kf / "confidence" / f"{ts}.png"), np.full((12, 16), 2, np.uint8))
        cam = {"fx": 30.0, "fy": 30.0, "cx": 16.0, "cy": 12.0, "width": 32, "height": 24, "timestamp": ts}
        cam.update({f"t_{r}{c}": float(r == c) for r in range(3) for c in range(4)})
        cam["t_03"] = 0.5 * i
        (kf / "cameras" / f"{ts}.json").write_text(json.dumps(cam))
    assert detect(tmp_path / "poly").name == "polycam"
    rec = resolve_recording(tmp_path / "poly", _ws(tmp_path))
    c = rec.primary_camera
    assert (c.width, c.height) == (W, H) and c.fx == pytest.approx(60.0)   # scaled from 32x24 to 64x48
    assert np.median(rec.load_depth_m(0)) == pytest.approx(2.0)
    assert rec.device_poses()[2][0, 3] == pytest.approx(1.0)


# ---------------------------------------------------------------- Stray Scanner ----

def test_stray(tmp_path):
    d = tmp_path / "stray"
    (d / "depth").mkdir(parents=True)
    (d / "confidence").mkdir()
    frames = [_img(i, 96, 72) for i in range(8)]
    _write_video(d / "rgb.mp4", frames, fps=8)
    np.savetxt(d / "camera_matrix.csv", np.array([[70.0, 0, 48], [0, 70.0, 36], [0, 0, 1]]), delimiter=",")
    rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw"]
    for i in range(8):
        cv2.imwrite(str(d / "depth" / f"{i:06d}.png"), np.full((18, 24), 1200, np.uint16))
        cv2.imwrite(str(d / "confidence" / f"{i:06d}.png"), np.full((18, 24), 2, np.uint8))
        rows.append(f"{i / 8}, {i}, {0.01 * i}, 0, 0, 0, 0, 0, 1")
    (d / "odometry.csv").write_text("\n".join(rows))
    assert detect(d).name == "stray"
    rec = resolve_recording(d, _ws(tmp_path), opts=InputOptions(video_fps=4.0))
    assert len(rec.color_frames()) == 4                       # 8 fps -> every 2nd frame
    assert np.median(rec.load_depth_m(1)) == pytest.approx(1.2)
    assert rec.device_poses()[1][0, 3] == pytest.approx(0.02)   # frame 2 of the source


# ---------------------------------------------------------------- SDK adapters (fake SDKs) ----

def _fake_realsense(n=3):
    rs = types.ModuleType("pyrealsense2")

    class Intr:
        fx, fy, ppx, ppy, width, height, coeffs = 55.0, 55.0, 32.0, 24.0, W, H, [0, 0, 0, 0, 0]

    class Prof:
        def as_video_stream_profile(self):
            return self

        def get_intrinsics(self):
            return Intr()

        def format(self):
            return "format.rgb8"

    class F:
        def __init__(self, data, ts):
            self.data, self.ts, self.profile = data, ts, Prof()

        def __bool__(self):
            return True

        def get_data(self):
            return self.data

        def get_timestamp(self):
            return self.ts

    class FS:
        def __init__(self, i):
            self.i = i

        def get_color_frame(self):
            return F(_img(self.i)[:, :, ::-1].copy(), 1000.0 + 33.3 * self.i)

        def get_depth_frame(self):
            return F(np.full((H, W), 1500, np.uint16), 1000.0 + 33.3 * self.i)

    state = {"i": 0}

    class Pipeline:
        def start(self, cfg):
            dev = types.SimpleNamespace(
                as_playback=lambda: types.SimpleNamespace(set_real_time=lambda b: None),
                first_depth_sensor=lambda: types.SimpleNamespace(get_depth_scale=lambda: 0.001))
            return types.SimpleNamespace(get_device=lambda: dev)

        def wait_for_frames(self, timeout):
            if state["i"] >= n:
                raise RuntimeError("end")
            state["i"] += 1
            return FS(state["i"] - 1)

        def stop(self):
            pass

    rs.pipeline = Pipeline
    rs.config = lambda: types.SimpleNamespace(enable_device_from_file=lambda p, repeat_playback=False: None)
    rs.stream = types.SimpleNamespace(color="color")
    rs.align = lambda s: types.SimpleNamespace(process=lambda fs: fs)
    return rs


def test_realsense_fake_sdk(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", _fake_realsense())
    (tmp_path / "scan.bag").write_bytes(b"rosbag")
    assert detect(tmp_path / "scan.bag").name == "realsense"
    rec = resolve_recording(tmp_path / "scan.bag", _ws(tmp_path))
    assert len(rec.color_frames()) == 3 and rec.primary_camera.fx == 55.0
    assert np.median(rec.load_depth_m(0)) == pytest.approx(1.5) and rec.depth_paired == "aligned"


def test_kinect_fake_sdk(tmp_path, monkeypatch):
    k4a = types.ModuleType("pyk4a")
    k4a.CalibrationType = types.SimpleNamespace(COLOR="color")

    class PB:
        def __init__(self, p):
            self.i = 0
            self.calibration = types.SimpleNamespace(
                get_camera_matrix=lambda t: np.array([[58.0, 0, 32], [0, 58.0, 24], [0, 0, 1]]),
                get_distortion_coefficients=lambda t: np.array([0.1, -0.05, 0, 0, 0, 0, 0, 0]))

        def open(self):
            pass

        def close(self):
            pass

        def get_next_capture(self):
            if self.i >= 2:
                raise EOFError
            self.i += 1
            bgra = np.dstack([_img(self.i), np.full((H, W), 255, np.uint8)])
            return types.SimpleNamespace(color=bgra, transformed_depth=np.full((H, W), 900, np.uint16),
                                         color_timestamp_usec=self.i * 33333)
    k4a.PyK4APlayback = PB
    monkeypatch.setitem(sys.modules, "pyk4a", k4a)
    (tmp_path / "room.mkv").write_bytes(b"\x1aE\xdf\xa3")
    recs = resolve_recordings(tmp_path / "room.mkv", _ws(tmp_path), fmt="kinect")
    rec = recs[0]
    c = rec.primary_camera
    assert c.model == "OPENCV" and c.params[4] == pytest.approx(0.1)          # distortion kept
    assert np.median(rec.load_depth_m(1)) == pytest.approx(0.9)


def test_zed_fake_sdk(tmp_path, monkeypatch):
    sl = types.ModuleType("pyzed.sl")
    pyzed = types.ModuleType("pyzed")
    pyzed.sl = sl
    sl.ERROR_CODE = types.SimpleNamespace(SUCCESS=0, END=1)
    sl.DEPTH_MODE = types.SimpleNamespace(ULTRA=1)
    sl.UNIT = types.SimpleNamespace(METER=1)
    sl.VIEW = types.SimpleNamespace(LEFT=0)
    sl.MEASURE = types.SimpleNamespace(DEPTH=0)
    sl.TIME_REFERENCE = types.SimpleNamespace(IMAGE=0)

    class Mat:
        def __init__(self):
            self.d = None

        def get_data(self):
            return self.d

    class Cam:
        def __init__(self):
            self.i = 0

        def open(self, init):
            return 0

        def get_camera_information(self):
            lc = types.SimpleNamespace(fx=62.0, fy=62.0, cx=32.0, cy=24.0)
            return types.SimpleNamespace(camera_configuration=types.SimpleNamespace(
                calibration_parameters=types.SimpleNamespace(left_cam=lc)))

        def grab(self, rt):
            self.i += 1
            return 0 if self.i <= 3 else 1

        def retrieve_image(self, m, v):
            m.d = np.dstack([_img(self.i), np.full((H, W), 255, np.uint8)])

        def retrieve_measure(self, m, v):
            d = np.full((H, W), 2.25, np.float32)
            d[0, 0] = np.nan
            m.d = d

        def get_timestamp(self, r):
            return types.SimpleNamespace(get_milliseconds=lambda: 1000 + 33 * self.i)

        def close(self):
            pass
    sl.Camera = Cam
    sl.Mat = Mat
    sl.RuntimeParameters = lambda: None
    sl.InitParameters = lambda: types.SimpleNamespace(set_from_svo_file=lambda p: None)
    monkeypatch.setitem(sys.modules, "pyzed", pyzed)
    monkeypatch.setitem(sys.modules, "pyzed.sl", sl)
    (tmp_path / "desk.svo2").write_bytes(b"svo")
    rec = resolve_recording(tmp_path / "desk.svo2", _ws(tmp_path))
    assert len(rec.color_frames()) == 3 and rec.primary_camera.fx == 62.0
    d = rec.load_depth_m(0)
    assert d[0, 0] == 0 and np.median(d) == pytest.approx(2.25)


def test_missing_sdk_message(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    (tmp_path / "x.bag").write_bytes(b"")
    from labsplat.adapters import MissingDependency
    with pytest.raises(MissingDependency, match="pyrealsense2"):
        resolve_recording(tmp_path / "x.bag", _ws(tmp_path))


# ---------------------------------------------------------------- discovery ----

def test_mixed_folder_discovery_and_cache(tmp_path):
    root = tmp_path / "day"
    from tests import synth
    synth.write_recording(root / "walkthrough_a", [np.zeros((synth.H, synth.W), np.uint16)] * 2)
    (root / "phone").mkdir(parents=True)
    for i in range(3):
        _save_exif(root / "phone" / f"{i}.jpg", _img(i), f35=24)
    _write_video(root / "clip.mp4", [_img(50 + i, 96, 72) for i in range(6)], fps=6)
    found = {p.name: a.name for p, a in find_sources(root)}
    assert found == {"walkthrough_a": "native", "phone": "images", "clip.mp4": "video"}
    recs = resolve_recordings(root, _ws(tmp_path))
    assert sorted(r.name for r in recs) == ["clip", "phone", "walkthrough_a"]
    one = resolve_recording(f"{root}::phone", _ws(tmp_path))
    marker = one.root / ".materialised"
    t0 = marker.stat().st_mtime
    resolve_recording(f"{root}::phone", _ws(tmp_path))                   # cached, not rebuilt
    assert marker.stat().st_mtime == t0
    with pytest.raises(ValueError, match="unknown --format"):
        resolve_recordings(root, _ws(tmp_path), fmt="nope")
