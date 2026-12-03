"""Depth-camera recordings read through their vendor SDKs (optional installs, imported only when used).

* SDK-backed ``.bag``  -> ``pyrealsense2``  (depth aligned to colour with ``rs.align``)
* SDK-backed ``.mkv``     -> ``pyk4a``         (``capture.transformed_depth`` = depth on the colour grid)
* SDK-backed ``.svo``   -> ``pyzed``         (rectified left image + depth measure, metres)

Factory intrinsics, depth scale and depth-to-colour alignment come from the recording itself.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..camera import CameraModel
from .base import Adapter, AdapterError, InputOptions, RecordingWriter, require


class RealSenseAdapter(Adapter):
    name = "realsense"

    @classmethod
    def detect(cls, path: Path) -> int:
        return 90 if path.is_file() and path.suffix.lower() == ".bag" else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        rs = require("pyrealsense2", "pip install pyrealsense2")
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device_from_file(str(path), repeat_playback=False)
        profile = pipe.start(cfg)
        dev = profile.get_device()
        dev.as_playback().set_real_time(False)
        scale = float(dev.first_depth_sensor().get_depth_scale())
        align = rs.align(rs.stream.color)
        cam = None
        last_ts = None
        try:
            while True:
                try:
                    frames = pipe.wait_for_frames(5000)
                except RuntimeError:
                    break   # end of file
                fs = align.process(frames)
                c, d = fs.get_color_frame(), fs.get_depth_frame()
                if not c:
                    continue
                ts = float(c.get_timestamp()) / 1000.0
                if last_ts is not None and ts <= last_ts:
                    break   # playback looped
                last_ts = ts
                if cam is None:
                    it = c.profile.as_video_stream_profile().get_intrinsics()
                    K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]])
                    cam = CameraModel.from_opencv(K, list(it.coeffs), it.width, it.height)
                    w.set_camera("0", cam)
                rgb = np.asanyarray(c.get_data())
                fmt = str(c.profile.format()).lower()
                if "bgr" in fmt:
                    rgb = rgb[:, :, ::-1]
                depth = np.asanyarray(d.get_data()).astype(np.float32) * scale if d else None
                w.add_frame(rgb=rgb, camera="0", timestamp=ts, depth_m=depth)
        finally:
            pipe.stop()
        w.depth_paired = "aligned"


def _is_k4a_mkv(path: Path) -> bool:
    ff = shutil.which("ffprobe")
    if not ff:
        return False
    r = subprocess.run([ff, "-v", "quiet", "-print_format", "json", "-show_streams", str(path)],
                       capture_output=True, text=True)
    try:
        streams = json.loads(r.stdout or "{}").get("streams", [])
    except json.JSONDecodeError:
        return False
    for s in streams:
        tags = {k.upper(): str(v).upper() for k, v in (s.get("tags") or {}).items()}
        if tags.get("TITLE") == "DEPTH" or any(k.startswith("K4A_") for k in tags):
            return True
    return False


class KinectAdapter(Adapter):
    name = "kinect"

    @classmethod
    def detect(cls, path: Path) -> int:
        return 80 if path.is_file() and path.suffix.lower() == ".mkv" and _is_k4a_mkv(path) else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        import cv2
        pyk4a = require("pyk4a", "pip install pyk4a (needs the Azure Kinect SDK)")
        pb = pyk4a.PyK4APlayback(str(path))
        pb.open()
        try:
            calib = pb.calibration
            K = np.asarray(calib.get_camera_matrix(pyk4a.CalibrationType.COLOR), float)
            dist = np.asarray(calib.get_distortion_coefficients(pyk4a.CalibrationType.COLOR), float).ravel()
            cam = None
            while True:
                try:
                    cap = pb.get_next_capture()
                except EOFError:
                    break
                if cap.color is None:
                    continue
                col = cap.color
                if col.ndim == 1:   # MJPG
                    col = cv2.imdecode(col, cv2.IMREAD_COLOR)
                rgb = col[:, :, 2::-1] if col.shape[2] == 4 else col[:, :, ::-1]
                if cam is None:
                    cam = CameraModel.from_opencv(K, dist, rgb.shape[1], rgb.shape[0])
                    w.set_camera("0", cam)
                td = cap.transformed_depth
                depth = td.astype(np.float32) * 0.001 if td is not None else None
                w.add_frame(rgb=np.ascontiguousarray(rgb), camera="0", timestamp=cap.color_timestamp_usec / 1e6,
                            depth_m=depth)
        finally:
            pb.close()
        w.depth_paired = "aligned"


class ZedAdapter(Adapter):
    name = "zed"

    @classmethod
    def detect(cls, path: Path) -> int:
        return 90 if path.is_file() and path.suffix.lower() in (".svo", ".svo2") else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        sl = require("pyzed.sl", "the ZED SDK's Python API (pyzed)")
        zcam = sl.Camera()
        init = sl.InitParameters()
        init.set_from_svo_file(str(path))
        init.svo_real_time_mode = False
        init.depth_mode = sl.DEPTH_MODE.ULTRA
        init.coordinate_units = sl.UNIT.METER
        if zcam.open(init) != sl.ERROR_CODE.SUCCESS:
            raise AdapterError(f"ZED SDK could not open {path}")
        try:
            lc = zcam.get_camera_information().camera_configuration.calibration_parameters.left_cam
            img, dep = sl.Mat(), sl.Mat()
            rt = sl.RuntimeParameters()
            cam = None
            while True:
                err = zcam.grab(rt)
                if err != sl.ERROR_CODE.SUCCESS:
                    break
                zcam.retrieve_image(img, sl.VIEW.LEFT)
                zcam.retrieve_measure(dep, sl.MEASURE.DEPTH)
                bgra = img.get_data()
                rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
                if cam is None:   # LEFT view is rectified: pinhole, no distortion
                    cam = CameraModel.pinhole(lc.fx, lc.fy, lc.cx, lc.cy, rgb.shape[1], rgb.shape[0])
                    w.set_camera("0", cam)
                d = np.nan_to_num(np.asarray(dep.get_data(), np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                ts = zcam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds() / 1000.0
                w.add_frame(rgb=rgb, camera="0", timestamp=ts, depth_m=d)
        finally:
            zcam.close()
        w.depth_paired = "aligned"
