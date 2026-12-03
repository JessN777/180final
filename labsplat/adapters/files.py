"""Adapters for camera-agnostic sources: our own folders, photo folders, video files, generic RGB-D."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..camera import CameraModel, focal_from_35mm
from ..depthtools import pair_by_timestamp, quat_xyzw_to_R, reproject_depth, upsample_depth
from .base import IMAGE_EXTS, VIDEO_EXTS, Adapter, AdapterError, InputOptions, MissingDependency, RecordingWriter


# ---------------------------------------------------------------------------
# native: color/ + depth/ + intrinsics.json (read in place)
# ---------------------------------------------------------------------------

class NativeAdapter(Adapter):
    """The pipeline's own format (``color/``, ``depth/``, ``intrinsics.json``). Read in place."""
    name = "native"
    in_place = True

    @classmethod
    def detect(cls, path: Path) -> int:
        return 100 if path.is_dir() and (path / "intrinsics.json").exists() and (path / "color").is_dir() else 0


# ---------------------------------------------------------------------------
# photo folders
# ---------------------------------------------------------------------------

def _image_files(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))


def _open_image(p: Path):
    from PIL import Image
    if p.suffix.lower() in (".heic", ".heif"):
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            raise MissingDependency("HEIC photos need the optional package 'pillow-heif'") from None
    return Image.open(p)


def read_exif(p: Path) -> dict:
    """Make/model/lens, focal lengths, capture time, orientation (missing keys are absent)."""
    out = {}
    with _open_image(p) as im:
        ex = im.getexif()
        for tag, key in ((271, "make"), (272, "model"), (274, "orientation")):
            if tag in ex:
                out[key] = ex[tag]
        try:
            sub = ex.get_ifd(0x8769)
        except Exception:  # noqa: BLE001
            sub = {}
        for tag, key in ((41989, "focal_35mm"), (37386, "focal_mm"), (42036, "lens"), (36867, "datetime")):
            if tag in sub:
                out[key] = sub[tag]
    for k in ("focal_35mm", "focal_mm"):
        if k in out:
            try:
                out[k] = float(out[k])
            except (TypeError, ValueError):
                out.pop(k)
    return out


class ImagesAdapter(Adapter):
    """Plain photo folders (phone, DSLR): EXIF rotation applied; focal length from EXIF when present;
    one camera per (body, lens, resolution, focal)."""
    name = "images"

    @classmethod
    def detect(cls, path: Path) -> int:
        return 20 if path.is_dir() and len(_image_files(path)) >= 2 else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        from PIL import ImageOps
        files = _image_files(path)
        infos = []
        for p in files:
            try:
                ex = read_exif(p)
            except MissingDependency:
                raise
            except Exception:  # noqa: BLE001
                ex = {}
            infos.append((str(ex.get("datetime", "")), p.name, p, ex))
        infos.sort(key=lambda t: (t[0], t[1]))
        for _, _, p, ex in infos:
            with _open_image(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                rgb = np.asarray(im)
            h, wd = rgb.shape[:2]
            f = focal_from_35mm(ex["focal_35mm"], wd, h) if ex.get("focal_35mm") else None
            key = "|".join(str(x) for x in (ex.get("make", "?"), ex.get("model", "?"), ex.get("lens", "?"), wd, h,
                                            round(ex.get("focal_35mm", 0) or 0, 1)))
            if key not in w.cameras:
                cam = opts.prior_camera(wd, h, f=f)
                cam.meta = {"focal_source": "exif_35mm" if f else f"default_fov_{opts.default_fov_deg}"}
                w.set_camera(key, cam)
            w.add_frame(rgb=rgb, camera=key)
        w.ordered = False


# ---------------------------------------------------------------------------
# video files
# ---------------------------------------------------------------------------

def ffmpeg_bin() -> str:
    b = shutil.which("ffmpeg")
    if not b:
        raise MissingDependency("video input needs ffmpeg on PATH")
    return b


def extract_video_frames(video: Path, out_dir: Path, fps: float | None) -> list[Path]:
    """ffmpeg -> JPEG frames (rotation metadata applied by ffmpeg's autorotate)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(video)]
    if fps:
        cmd += ["-vf", f"fps={fps}"]
    cmd += ["-q:v", "2", "-start_number", "0", str(out_dir / "%06d.jpg")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AdapterError(f"ffmpeg failed on {video}: {r.stderr[-400:]}")
    return sorted(out_dir.glob("*.jpg"))


def video_fps(video: Path) -> float:
    ff = shutil.which("ffprobe")
    if not ff:
        return 30.0
    r = subprocess.run([ff, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "default=nw=1:nk=1", str(video)], capture_output=True, text=True)
    try:
        num, den = r.stdout.strip().split("/")
        return float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        return 30.0


def sharpness(grey: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def select_sharp_frames(paths: list[Path], window: int, dup_threshold: float) -> list[int]:
    """Sharpest frame (Laplacian variance) per window of ``window`` frames; drop near-duplicates of the
    previously kept frame (mean abs difference of 64-px thumbnails < ``dup_threshold`` grey levels)."""
    import cv2
    keep, last = [], None
    for s in range(0, len(paths), max(1, window)):
        best, bs, bthumb = None, -1.0, None
        for i in range(s, min(s + window, len(paths))):
            g = cv2.imread(str(paths[i]), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            sc = sharpness(g)
            if sc > bs:
                thumb = cv2.resize(g, (64, max(1, int(64 * g.shape[0] / g.shape[1]))), interpolation=cv2.INTER_AREA)
                best, bs, bthumb = i, sc, thumb.astype(np.float32)
        if best is None:
            continue
        if last is not None and float(np.mean(np.abs(bthumb - last))) < dup_threshold:
            continue
        keep.append(best)
        last = bthumb
    return keep


class VideoAdapter(Adapter):
    """Video files: ffmpeg extraction at ``video.fps`` x ``sharpest_of``, sharpest per window, no duplicates."""
    name = "video"

    @classmethod
    def detect(cls, path: Path) -> int:
        return 40 if path.is_file() and path.suffix.lower() in VIDEO_EXTS else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        import cv2
        rate = opts.video_fps * max(1, opts.video_sharpest_of)
        with tempfile.TemporaryDirectory() as td:
            frames = extract_video_frames(path, Path(td), rate)
            if not frames:
                raise AdapterError(f"no frames in {path}")
            keep = select_sharp_frames(frames, opts.video_sharpest_of, opts.video_dup_threshold)
            first = cv2.imread(str(frames[keep[0]]))
            h, wd = first.shape[:2]
            cam = opts.prior_camera(wd, h)
            cam.meta = {"focal_source": f"default_fov_{opts.default_fov_deg}"}
            w.set_camera("0", cam)
            for i in keep:
                w.add_frame(src_jpeg=frames[i], camera="0", timestamp=i / rate)
        w.ordered = True
        w.meta["video"] = {"source_fps": video_fps(path), "extract_fps": rate, "kept": len(keep), "extracted": len(frames)}


# ---------------------------------------------------------------------------
# generic RGB-D folders (rgb/ + depth/, TUM-style association files)
# ---------------------------------------------------------------------------

_INTR_NAMES = ("intrinsics.json", "intrinsics.yaml", "intrinsics.yml", "camera.json", "camera.yaml", "camera.yml",
               "calibration.json", "calibration.yaml", "calib.yaml", "cam.yaml")


def _load_kv(p: Path) -> dict:
    import yaml
    txt = p.read_text()
    return json.loads(txt) if p.suffix == ".json" else (yaml.safe_load(txt) or {})


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        out[f"{prefix}{k}".lower()] = v
        out[str(k).lower()] = out.get(str(k).lower(), v)
    return out


def _cam_from_kv(kv: dict, width: int, height: int) -> CameraModel | None:
    f = _flat(kv)
    def g(*names):
        for n in names:
            if n in f and not isinstance(f[n], (dict, list)):
                return float(f[n])
        return None
    fx, fy, cx, cy = g("fx", "fl_x", "focal_x"), g("fy", "fl_y", "focal_y"), g("cx", "ppx"), g("cy", "ppy")
    if "k" in f and isinstance(f["k"], list) and fx is None:
        K = np.asarray(f["k"], float).reshape(3, 3)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if fx is None or cx is None:
        return None
    fy = fy if fy is not None else fx
    dist = [g(n) or 0.0 for n in ("k1", "k2", "p1", "p2", "k3")]
    if "dist" in f and isinstance(f["dist"], list):
        dist = list(map(float, f["dist"]))
    fish = str(f.get("model", f.get("camera_model", ""))).lower().find("fisheye") >= 0
    return CameraModel.from_opencv(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), dist,
                                   int(g("width", "w") or width), int(g("height", "h") or height), fisheye=fish)


def _read_assoc(p: Path) -> list[tuple[float, str]]:
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        a = line.split()
        if len(a) >= 2:
            out.append((float(a[0]), a[1]))
    return out


def _num(s: str):
    try:
        return float(s)
    except ValueError:
        m = re.search(r"(\d+(?:\.\d+)?)$", s)
        return float(m.group(1)) if m else None


class GenericRGBDAdapter(Adapter):
    """``rgb/`` (or ``color/``/``image/``) + ``depth/`` folders; intrinsics from a YAML/JSON file
    (fx, fy, cx, cy, optional k1..k3/dist, depth_scale, depth intrinsics + T_color_depth);
    TUM ``rgb.txt``/``depth.txt``/``groundtruth.txt`` for timestamps and poses."""
    name = "generic_rgbd"

    @staticmethod
    def _dirs(path: Path):
        rgb = next((path / n for n in ("rgb", "color", "colour", "image", "images") if (path / n).is_dir()), None)
        dep = path / "depth" if (path / "depth").is_dir() else None
        return rgb, dep

    @classmethod
    def detect(cls, path: Path) -> int:
        if not path.is_dir() or (path / "intrinsics.json").exists() and (path / "color").is_dir():
            return 0
        rgb, dep = cls._dirs(path)
        return 60 if rgb is not None and dep is not None else 0

    @classmethod
    def materialise(cls, path: Path, w: RecordingWriter, opts: InputOptions) -> None:
        import cv2
        from ..recording import parse_depth_units
        rgb_dir, dep_dir = cls._dirs(path)
        tum = (path / "rgb.txt").exists() and (path / "depth.txt").exists()
        if tum:
            rgb_list = [(t, path / f) for t, f in _read_assoc(path / "rgb.txt")]
            dep_list = [(t, path / f) for t, f in _read_assoc(path / "depth.txt")]
        else:
            rgb_list = [(_num(p.stem), p) for p in _image_files(rgb_dir)]
            dep_list = [(_num(p.stem), p) for p in _image_files(dep_dir)]
        kv = {}
        for n in _INTR_NAMES:
            if (path / n).exists():
                kv = _load_kv(path / n)
                break
        fkv = _flat(kv) if kv else {}
        first = cv2.imread(str(rgb_list[0][1]))
        h, wd = first.shape[:2]
        cam = _cam_from_kv(kv, wd, h) if kv else None
        if cam is None:
            cam = opts.prior_camera(wd, h)
        w.set_camera("0", cam)
        units_src = next((fkv[k] for k in ("depth_units", "depth_scale", "depth_factor", "depth_unit") if k in fkv), None)
        if units_src is None:
            units_src = 5000.0 if tum else 0.001        # TUM depth: 5000 units per metre
        mpu = parse_depth_units(units_src, opts.depth_units)
        cam_d = _cam_from_kv(kv["depth_intrinsics"], wd, h) if isinstance(kv.get("depth_intrinsics"), dict) else None
        T_cd = np.asarray(kv["T_color_depth"], float).reshape(4, 4) if "T_color_depth" in kv else np.eye(4)
        # pairing
        ts_ok = all(t is not None for t, _ in rgb_list) and all(t is not None for t, _ in dep_list)
        same_names = {p.stem for _, p in rgb_list} == {p.stem for _, p in dep_list}
        if same_names:
            by_stem = {p.stem: p for _, p in dep_list}
            pairs = [by_stem.get(p.stem) for _, p in rgb_list]
            w.depth_paired = "aligned"
        elif ts_ok and (tum or len(rgb_list) != len(dep_list)):
            idx = pair_by_timestamp([t for t, _ in rgb_list], [t for t, _ in dep_list], opts.max_pair_dt_s)
            pairs = [dep_list[j][1] if j >= 0 else None for j in idx]
            w.depth_paired = "timestamp"
        else:
            pairs = [dep_list[i][1] if i < len(dep_list) else None for i in range(len(rgb_list))]
            w.depth_paired = "index"
        gt = {}
        if (path / "groundtruth.txt").exists():
            rows = []
            for line in (path / "groundtruth.txt").read_text().splitlines():
                a = line.split()
                if a and not a[0].startswith("#") and len(a) >= 8:
                    rows.append([float(x) for x in a[:8]])
            if rows:
                rows = np.array(rows)
                j = pair_by_timestamp([t for t, _ in rgb_list], rows[:, 0], max(opts.max_pair_dt_s, 0.05))
                for i, jj in enumerate(j):
                    if jj >= 0:
                        T = np.eye(4)
                        T[:3, :3] = quat_xyzw_to_R(rows[jj, 4:8])
                        T[:3, 3] = rows[jj, 1:4]
                        gt[i] = T
        for i, ((t, rp), dp) in enumerate(zip(rgb_list, pairs)):
            img = cv2.imread(str(rp), cv2.IMREAD_COLOR)
            depth = None
            if dp is not None:
                raw = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                if raw is not None:
                    d = raw.astype(np.float32) * np.float32(mpu)
                    if cam_d is not None:
                        d = reproject_depth(d, cam_d, cam, T_cd)
                    elif d.shape != (h, wd):
                        d = upsample_depth(d, (wd, h), opts.upsample)
                    depth = d
            w.add_frame(rgb=img[:, :, ::-1], camera="0", timestamp=t, depth_m=depth, pose_c2w=gt.get(i))
        w.meta["depth_m_per_unit_source"] = mpu
