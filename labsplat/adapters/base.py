"""Adapter interface and the writer that produces a normalised recording folder.

A normalised recording is the folder format the pipeline reads::

    <name>/
      color/NNNNNN.jpg            colour frames, upright (EXIF/rotation applied)
      depth/NNNNNN.png            optional; uint16 mm, ON THE COLOUR PIXEL GRID, 0 = no reading
      intrinsics.json             intrinsics_color (primary camera, for compatibility), width, height,
                                  frames, timestamps[], depth_units, cameras{key: CameraModel},
                                  frame_camera{idx: key}, depth_paired, ordered, source{}
      poses.json                  optional device poses: {"convention": "c2w_opencv_metres", "poses": {idx: 4x4}}

``depth_paired``: ``index`` (depth file i belongs to colour i up to an unknown frame offset, which
the pipeline searches), ``timestamp`` or ``aligned`` (already paired; offset fixed at 0).
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..camera import CameraModel
from ..depthtools import depth_to_u16_mm


class AdapterError(RuntimeError):
    pass


class MissingDependency(AdapterError):
    pass


@dataclass
class InputOptions:
    """Adapter settings (the ``input``/``video``/``images`` config sections, flattened)."""
    min_confidence: int = 2
    max_pair_dt_s: float = 0.02
    upsample: str = "edge"
    depth_units: str = "auto"
    video_fps: float = 4.0
    video_sharpest_of: int = 3
    video_dup_threshold: float = 2.0
    default_fov_deg: float = 65.0
    unknown_camera_model: str = "SIMPLE_RADIAL"
    fisheye_fov_deg: float = 120.0
    jpeg_quality: int = 95
    extra: dict = field(default_factory=dict)

    @staticmethod
    def from_config(cfg) -> "InputOptions":
        if cfg is None:
            return InputOptions()
        i, v, im, s = cfg.input, cfg.video, cfg.images, cfg.sfm
        return InputOptions(i.min_confidence, i.max_pair_dt_s, i.upsample, cfg.depth.units, v.fps, v.sharpest_of,
                            v.dup_threshold, im.default_fov_deg, s.unknown_camera_model, s.fisheye_fov_deg)

    def prior_camera(self, width: int, height: int, f: Optional[float] = None, fov_deg: Optional[float] = None
                     ) -> CameraModel:
        """Unknown camera: prior with focal ``f`` (pixels) or a field of view; fisheye if very wide."""
        if f is None:
            fov = fov_deg or self.default_fov_deg
            f = 0.5 * max(width, height) / np.tan(np.radians(fov) / 2)
        fov = float(np.degrees(2 * np.arctan(0.5 * max(width, height) / f)))
        model = "OPENCV_FISHEYE" if fov >= self.fisheye_fov_deg else self.unknown_camera_model
        return CameraModel.prior(model, width, height, f)


class RecordingWriter:
    """Builds a normalised recording in a temp dir and moves it into place on ``finish``."""

    def __init__(self, out: Path, opts: InputOptions):
        self.out = Path(out)
        self.tmp = self.out.with_name(self.out.name + ".partial")
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        (self.tmp / "color").mkdir(parents=True)
        self.opts = opts
        self.cameras: dict[str, CameraModel] = {}
        self.frame_camera: dict[int, str] = {}
        self.timestamps: dict[int, float] = {}
        self.poses: dict[int, list] = {}
        self.has_depth = False
        self.depth_paired = "aligned"
        self.ordered = True
        self.meta: dict = {}
        self.n = 0

    def set_camera(self, key: str, cam: CameraModel) -> None:
        self.cameras[key] = cam

    def add_frame(self, rgb: Optional[np.ndarray] = None, src_jpeg: Optional[Path] = None, camera: str = "0",
                  timestamp: Optional[float] = None, depth_m: Optional[np.ndarray] = None,
                  pose_c2w: Optional[np.ndarray] = None) -> int:
        """Append one frame. ``depth_m`` must already be on this frame's colour grid (use depthtools)."""
        import cv2
        idx = self.n
        self.n += 1
        dst = self.tmp / "color" / f"{idx:06d}.jpg"
        if src_jpeg is not None:
            shutil.copy2(src_jpeg, dst)
        else:
            ok = cv2.imwrite(str(dst), np.ascontiguousarray(rgb[:, :, ::-1]),
                             [cv2.IMWRITE_JPEG_QUALITY, self.opts.jpeg_quality])
            if not ok:
                raise AdapterError(f"cannot write {dst}")
        if camera not in self.cameras:
            raise AdapterError(f"camera {camera!r} not set before add_frame")
        self.frame_camera[idx] = camera
        if timestamp is not None:
            self.timestamps[idx] = float(timestamp)
        if depth_m is not None:
            cam = self.cameras[camera]
            if depth_m.shape != (cam.height, cam.width):
                raise AdapterError(f"depth {depth_m.shape} is not on the colour grid {(cam.height, cam.width)}")
            (self.tmp / "depth").mkdir(exist_ok=True)
            cv2.imwrite(str(self.tmp / "depth" / f"{idx:06d}.png"), depth_to_u16_mm(depth_m))
            self.has_depth = True
        if pose_c2w is not None:
            self.poses[idx] = np.asarray(pose_c2w, float).tolist()
        return idx

    def finish(self, source: dict) -> Path:
        if self.n == 0:
            raise AdapterError(f"no frames produced from {source}")
        prim_key = max(self.cameras, key=lambda k: sum(1 for v in self.frame_camera.values() if v == k))
        prim = self.cameras[prim_key]
        meta = {
            "intrinsics_color": {"fx": prim.fx, "fy": prim.fy, "cx": prim.cx, "cy": prim.cy},
            "width": prim.width, "height": prim.height, "frames": self.n,
            "seconds": (max(self.timestamps.values()) - min(self.timestamps.values())) if self.timestamps else None,
            "timestamps": [self.timestamps.get(i) for i in range(self.n)],
            "depth_units": 0.001 if self.has_depth else None,
            "cameras": {k: c.to_dict() for k, c in self.cameras.items()},
            "frame_camera": {str(i): k for i, k in self.frame_camera.items()},
            "depth_paired": self.depth_paired if self.has_depth else None,
            "ordered": self.ordered, "source": source, **self.meta,
        }
        (self.tmp / "intrinsics.json").write_text(json.dumps(meta, indent=1))
        if self.poses:
            (self.tmp / "poses.json").write_text(json.dumps({"convention": "c2w_opencv_metres",
                                                             "poses": {str(k): v for k, v in self.poses.items()}}))
        (self.tmp / ".materialised").write_text(json.dumps(source))
        if self.out.exists():
            shutil.rmtree(self.out)
        os.replace(self.tmp, self.out)
        return self.out


class Adapter:
    """One input format. Subclasses implement ``detect`` and ``materialise`` (and ``in_place`` if the
    source already is a normalised recording)."""

    name = "base"
    in_place = False          # True: the source folder is read directly, nothing is written

    @classmethod
    def detect(cls, path: Path) -> int:
        """0 = not this format; higher = more confident."""
        return 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        raise NotImplementedError

    @classmethod
    def recording_name(cls, path: Path) -> str:
        return path.stem if path.is_file() else path.name


def require(module: str, extra: str):
    """Import an optional SDK, with a clear message when it is missing."""
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise MissingDependency(f"this input needs the optional package '{module}' ({extra}): {e}") from None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
