"""Mobile LiDAR exports: Record3D, Polycam raw data, Stray Scanner.

All three give low-resolution depth (typically 256x192) with confidence maps and ARKit
camera-to-world poses (OpenGL camera axes: x right, y up, looking down -z). Depth is
upsampled to the colour grid, low-confidence pixels are dropped, and poses are converted to
OpenCV camera axes in metres.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from ..camera import CameraModel
from ..depthtools import ARKIT_TO_OPENCV, apply_confidence, quat_xyzw_to_R, upsample_depth
from .base import Adapter, AdapterError, InputOptions, MissingDependency, RecordingWriter
from .files import extract_video_frames, video_fps


def _rgb(path: Path) -> np.ndarray:
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise AdapterError(f"cannot read {path}")
    return im[:, :, ::-1]


def _depth_frame(d: np.ndarray, conf, cam: CameraModel, opts: InputOptions) -> np.ndarray:
    d = apply_confidence(d.astype(np.float32), conf, opts.min_confidence)
    return upsample_depth(d, (cam.width, cam.height), opts.upsample)


# ---------------------------------------------------------------------------
# Record3D ("EXR + JPG" / raw export)
# ---------------------------------------------------------------------------

def read_float_depth(p: Path, shape: tuple[int, int]) -> np.ndarray:
    """Record3D depth: ``.depth`` (lzfse-compressed float32) or ``.exr``."""
    if p.suffix == ".depth":
        try:
            import liblzfse
        except ImportError:
            raise MissingDependency("Record3D .depth files need the optional package 'pyliblzfse'") from None
        raw = liblzfse.decompress(p.read_bytes())
        return np.frombuffer(raw, np.float32).reshape(shape).copy()
    if p.suffix == ".exr":
        import os
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        import cv2
        d = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if d is None:
            try:
                import OpenEXR  # noqa: F401
                import imageio.v3 as iio
                d = iio.imread(p)
            except ImportError:
                raise MissingDependency("Record3D .exr depth needs OpenCV built with OpenEXR or 'imageio'+'OpenEXR'") from None
        return (d[..., 0] if d.ndim == 3 else d).astype(np.float32)
    raise AdapterError(f"unknown depth file {p}")


def read_conf(p: Path, shape) -> np.ndarray | None:
    if not p.exists():
        return None
    try:
        import liblzfse
    except ImportError:
        return None
    return np.frombuffer(liblzfse.decompress(p.read_bytes()), np.uint8).reshape(shape).copy()


class Record3DAdapter(Adapter):
    name = "record3d"

    @staticmethod
    def _meta_path(path: Path):
        for n in ("metadata", "metadata.json"):
            if (path / n).is_file():
                return path / n
        return None

    @classmethod
    def detect(cls, path: Path) -> int:
        return 90 if path.is_dir() and cls._meta_path(path) and (path / "rgbd").is_dir() else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        meta = json.loads(cls._meta_path(path).read_text())
        W, H = int(meta["w"]), int(meta["h"])
        dw, dh = int(meta.get("dw", W)), int(meta.get("dh", H))
        K = np.asarray(meta["K"], float).reshape(3, 3).T          # stored column-major
        cam = CameraModel.pinhole(K[0, 0], K[1, 1], K[0, 2], K[1, 2], W, H)
        w.set_camera("0", cam)
        poses = meta.get("poses", [])
        fps = float(meta.get("fps", 30))
        rgbd = path / "rgbd"
        idxs = sorted(int(p.stem) for p in rgbd.glob("*.jpg"))
        for i in idxs:
            d = None
            for ext in (".depth", ".exr"):
                if (rgbd / f"{i}{ext}").exists():
                    d = read_float_depth(rgbd / f"{i}{ext}", (dh, dw))
                    break
            depth = _depth_frame(d, read_conf(rgbd / f"{i}.conf", (dh, dw)), cam, opts) if d is not None else None
            pose = None
            if i < len(poses):
                qx, qy, qz, qw, tx, ty, tz = poses[i]
                T = np.eye(4)
                T[:3, :3] = quat_xyzw_to_R([qx, qy, qz, qw])
                T[:3, 3] = [tx, ty, tz]
                pose = T @ ARKIT_TO_OPENCV
            w.add_frame(rgb=_rgb(rgbd / f"{i}.jpg"), camera="0", timestamp=i / fps, depth_m=depth, pose_c2w=pose)
        w.depth_paired = "aligned"


# ---------------------------------------------------------------------------
# Polycam "raw data" export
# ---------------------------------------------------------------------------

class PolycamAdapter(Adapter):
    name = "polycam"

    @staticmethod
    def _root(path: Path):
        kf = path / "keyframes" if (path / "keyframes").is_dir() else path
        if (kf / "cameras").is_dir() and (kf / "images").is_dir():
            return kf
        if (kf / "corrected_cameras").is_dir() and (kf / "corrected_images").is_dir():
            return kf
        return None

    @classmethod
    def detect(cls, path: Path) -> int:
        return 90 if path.is_dir() and cls._root(path) is not None else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        import cv2
        kf = cls._root(path)
        cams_dir = kf / "corrected_cameras" if (kf / "corrected_cameras").is_dir() else kf / "cameras"
        imgs_dir = kf / "corrected_images" if (kf / "corrected_images").is_dir() else kf / "images"
        for cj in sorted(cams_dir.glob("*.json"), key=lambda p: float(p.stem) if p.stem.replace(".", "").isdigit() else p.stem):
            c = json.loads(cj.read_text())
            stem = cj.stem
            img_p = next((imgs_dir / f"{stem}{e}" for e in (".jpg", ".png") if (imgs_dir / f"{stem}{e}").exists()), None)
            if img_p is None:
                continue
            rgb = _rgb(img_p)
            H, W = rgb.shape[:2]
            sx, sy = W / float(c.get("width", W)), H / float(c.get("height", H))
            cam = CameraModel.pinhole(c["fx"] * sx, c["fy"] * sy, c["cx"] * sx, c["cy"] * sy, W, H)
            key = "|".join(f"{v:.3f}" for v in cam.params) + f"|{W}x{H}"
            if key not in w.cameras:
                w.set_camera(key, cam)
            T = np.eye(4)
            T[:3, :] = [[c[f"t_{r}{k}"] for k in range(4)] for r in range(3)]
            depth = None
            dp = kf / "depth" / f"{stem}.png"
            if dp.exists():
                d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001
                cp = kf / "confidence" / f"{stem}.png"
                conf = cv2.imread(str(cp), cv2.IMREAD_UNCHANGED) if cp.exists() else None
                if conf is not None and conf.max() > 2:     # some exports store 0/127/255
                    conf = np.round(conf.astype(np.float32) / 127.5).astype(np.uint8)
                depth = _depth_frame(d, conf, cam, opts)
            ts = c.get("timestamp")
            w.add_frame(rgb=rgb, camera=key, timestamp=float(ts) if ts is not None else None, depth_m=depth,
                        pose_c2w=T @ ARKIT_TO_OPENCV)
        w.depth_paired = "aligned"


# ---------------------------------------------------------------------------
# Stray Scanner
# ---------------------------------------------------------------------------

class StrayAdapter(Adapter):
    name = "stray"

    @classmethod
    def detect(cls, path: Path) -> int:
        return 90 if path.is_dir() and (path / "rgb.mp4").exists() and (path / "camera_matrix.csv").exists() else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        import cv2
        K = np.loadtxt(path / "camera_matrix.csv", delimiter=",").reshape(3, 3)
        odo = {}
        if (path / "odometry.csv").exists():
            rows = np.loadtxt(path / "odometry.csv", delimiter=",", skiprows=1, ndmin=2)
            for r in rows:   # timestamp, frame, x, y, z, qx, qy, qz, qw
                T = np.eye(4)
                T[:3, :3] = quat_xyzw_to_R(r[5:9])
                T[:3, 3] = r[2:5]
                odo[int(r[1])] = (float(r[0]), T @ ARKIT_TO_OPENCV)
        src_fps = video_fps(path / "rgb.mp4")
        step = max(1, int(round(src_fps / max(opts.video_fps, 1e-6))))
        with tempfile.TemporaryDirectory() as td:
            frames = extract_video_frames(path / "rgb.mp4", Path(td), None)
            first = cv2.imread(str(frames[0]))
            H, W = first.shape[:2]
            cam = CameraModel.pinhole(K[0, 0], K[1, 1], K[0, 2], K[1, 2], W, H)
            w.set_camera("0", cam)
            for i in range(0, len(frames), step):
                dp = path / "depth" / f"{i:06d}.png"
                depth = None
                if dp.exists():
                    d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001
                    cp = path / "confidence" / f"{i:06d}.png"
                    conf = cv2.imread(str(cp), cv2.IMREAD_UNCHANGED) if cp.exists() else None
                    depth = _depth_frame(d, conf, cam, opts)
                t, pose = odo.get(i, (i / src_fps, None))
                w.add_frame(src_jpeg=frames[i], camera="0", timestamp=t, depth_m=depth, pose_c2w=pose)
        w.depth_paired = "aligned"
