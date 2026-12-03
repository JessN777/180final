"""Recording folders with numbered colour JPEGs, optional aligned depth PNGs, and intrinsics.json.

Native calibration uses intrinsics_color {fx, fy, cx, cy}, optional width/height, and depth_units.
Adapter metadata can add camera models, frame-to-camera assignments, depth pairing, and device poses.
Additional recorder metadata is retained in meta.
"""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

FRAME_RE = re.compile(r"(\d+)\.(jpg|jpeg|png)$", re.I)


def frame_index(name: str) -> int:
    m = FRAME_RE.search(Path(name).name)
    if not m:
        raise ValueError(f"cannot parse frame index from {name}")
    return int(m.group(1))


def frame_name(idx: int, ext: str = "jpg", width: int = 6) -> str:
    return f"{idx:0{width}d}.{ext}"


_UNIT_PREFIXES = (  # checked in order; first match wins
    ("millimet", 0.001), ("mm", 0.001), ("centimet", 0.01), ("cm", 0.01), ("met", 1.0), ("m", 1.0),
)


def _parse_unit_word(s: str):
    """Leading unit word of a free-form string, e.g. 'millimeters, uint16, 0 = no reading' -> 0.001."""
    word = re.split(r"[\s,;:()/]+", s.strip().lower(), maxsplit=1)[0]
    for prefix, val in _UNIT_PREFIXES:
        if word.startswith(prefix) and (len(prefix) > 2 or word == prefix):
            return val
    return None


def parse_depth_units(value, override="auto") -> float:
    """Return metres per depth unit.

    ``override`` (config ``depth.units``) wins unless ``auto``; it may be a number such as
    ``0.001`` or a word such as ``mm`` / ``millimeters``. ``value`` from intrinsics.json may be a
    number (metres per unit if < 1, else units per metre) or a string. Strings are matched on
    their leading unit word, so ``"millimeters, uint16, 0 = no reading"`` reads as 0.001.
    """
    if override not in ("auto", "", None):
        return parse_depth_units(override)
    if value is None:
        return 0.001
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        if v <= 0:
            raise ValueError(f"bad depth_units {value}")
        return v if v < 1 else 1.0 / v
    s = str(value).strip()
    try:
        return parse_depth_units(float(s))
    except ValueError:
        pass
    unit = _parse_unit_word(s)
    if unit is None:
        raise ValueError(f"unrecognised depth_units {value!r}; set depth.units in the config (e.g. mm or 0.001)")
    return unit


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def colmap_params(self) -> str:
        return f"{self.fx!r},{self.fy!r},{self.cx!r},{self.cy!r}"

    def rel_diff(self, other: "Intrinsics") -> float:
        a = np.array([self.fx, self.fy, self.cx, self.cy])
        b = np.array([other.fx, other.fy, other.cx, other.cy])
        return float(np.max(np.abs(a - b) / np.abs(a)))


class Recording:
    """A normalised recording folder (``color/``, optional ``depth/``, ``intrinsics.json``).

    Folders written by :mod:`labsplat.adapters` add ``cameras`` (with distortion and whether the
    intrinsics are known), ``frame_camera``, ``depth_paired``, ``ordered`` and ``poses.json``.
    Older folders without those keys are a single known PINHOLE camera with index-paired depth.
    """

    def __init__(self, root: Path, depth_units_override: str = "auto"):
        from .camera import CameraModel
        self.root = Path(root)
        if not (self.root / "intrinsics.json").exists():
            raise FileNotFoundError(f"{self.root} has no intrinsics.json -- not a recording folder")
        self.meta = json.loads((self.root / "intrinsics.json").read_text())
        w, h = self.meta.get("width"), self.meta.get("height")
        if w is None or h is None:
            w, h = self._probe_size()
        if self.meta.get("cameras"):
            self.cameras = {k: CameraModel.from_dict(v) for k, v in self.meta["cameras"].items()}
            self.frame_camera = {int(k): v for k, v in (self.meta.get("frame_camera") or {}).items()}
        else:
            ic = self.meta["intrinsics_color"]
            self.cameras = {"0": CameraModel.pinhole(ic["fx"], ic["fy"], ic["cx"], ic["cy"], w, h)}
            self.frame_camera = {}
        prim = self.primary_camera
        self.intr = Intrinsics(prim.fx, prim.fy, prim.cx, prim.cy, prim.width, prim.height)
        normalised = "source" in self.meta     # written by an adapter: depth is always uint16 mm
        self.depth_scale = parse_depth_units(self.meta.get("depth_units"), "auto" if normalised else depth_units_override)
        self.color_dir = self.root / "color"
        self.depth_dir = self.root / "depth"
        self._depth_index = None

    @property
    def name(self) -> str:
        return self.root.name

    # -- cameras ---------------------------------------------------------------
    @property
    def primary_key(self) -> str:
        if not self.frame_camera:
            return next(iter(self.cameras))
        counts = {}
        for v in self.frame_camera.values():
            counts[v] = counts.get(v, 0) + 1
        return max(counts, key=counts.get)

    @property
    def primary_camera(self):
        return self.cameras[self.primary_key]

    def camera_key(self, idx: int) -> str:
        return self.frame_camera.get(idx, self.primary_key)

    def camera_for(self, idx: int):
        return self.cameras[self.camera_key(idx)]

    def camera_groups(self) -> dict[str, list[Path]]:
        """camera key -> colour frame paths using it."""
        out: dict[str, list[Path]] = {}
        for p in self.color_frames():
            out.setdefault(self.camera_key(frame_index(p.name)), []).append(p)
        return out

    @property
    def intrinsics_known(self) -> bool:
        return all(c.known for c in self.cameras.values())

    # -- depth / poses ---------------------------------------------------------
    @property
    def has_depth(self) -> bool:
        return self.depth_dir.is_dir() and any(self.depth_dir.glob("*.png"))

    @property
    def depth_paired(self) -> str:
        """``index`` (search a frame offset) or ``timestamp``/``aligned`` (offset fixed at 0)."""
        return self.meta.get("depth_paired") or "index"

    @property
    def ordered(self) -> bool:
        return bool(self.meta.get("ordered", True))

    def device_poses(self) -> dict[int, np.ndarray]:
        """Device poses (camera-to-world, OpenCV axes, metres) if the source had them."""
        p = self.root / "poses.json"
        if not p.exists():
            return {}
        d = json.loads(p.read_text())
        return {int(k): np.asarray(v, float) for k, v in d.get("poses", {}).items()}

    def _probe_size(self):
        import cv2
        first = next(iter(sorted((self.root / "color").glob("*.jpg"))), None)
        if first is None:
            return 1280, 720
        im = cv2.imread(str(first), cv2.IMREAD_UNCHANGED)
        return im.shape[1], im.shape[0]

    def color_frames(self) -> list[Path]:
        return sorted(p for p in self.color_dir.iterdir() if FRAME_RE.search(p.name))

    def depth_path(self, color_idx: int, offset: int = 0) -> Optional[Path]:
        if self._depth_index is None:
            self._depth_index = ({frame_index(p.name): p for p in self.depth_dir.glob("*.png")}
                                 if self.depth_dir.is_dir() else {})
        return self._depth_index.get(color_idx + offset)

    def load_depth_m(self, color_idx: int, offset: int = 0) -> Optional[np.ndarray]:
        """Depth in metres (float32, 0 = invalid) for colour frame ``color_idx`` with frame offset."""
        p = self.depth_path(color_idx, offset)
        if p is None:
            return None
        return _load_depth(str(p), self.depth_scale)

    def load_color(self, color_idx: int) -> np.ndarray:
        import cv2
        p = self.color_dir / frame_name(color_idx)
        if not p.exists():
            cands = list(self.color_dir.glob(f"*{color_idx}.jpg"))
            cands = [c for c in cands if frame_index(c.name) == color_idx]
            if not cands:
                raise FileNotFoundError(p)
            p = cands[0]
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        return im[:, :, ::-1].copy()  # RGB


@lru_cache(maxsize=64)
def _load_depth(path: str, scale: float) -> np.ndarray:
    import cv2
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if d is None:
        raise IOError(f"cannot read depth {path}")
    return d.astype(np.float32) * np.float32(scale)


def sample_depth(depth: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Nearest-pixel depth at COLMAP keypoint coords (pixel centres at +0.5)."""
    h, w = depth.shape
    u = np.floor(xy[:, 0]).astype(np.int64)
    v = np.floor(xy[:, 1]).astype(np.int64)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.zeros(len(xy), np.float32)
    out[ok] = depth[v[ok], u[ok]]
    return out


ZIP_MEMBER_SEP = "::"


def _extract_zip(p: Path, recordings_dir: Path) -> Path:
    """Extract a recording zip (once) into ``recordings_dir/<zip stem>/``; the zip is never modified."""
    recordings_dir.mkdir(parents=True, exist_ok=True)
    dest = recordings_dir / p.stem
    done = dest / ".extracted"
    if not done.exists():
        with zipfile.ZipFile(p) as zf:
            for n in zf.namelist():
                if n.startswith("/") or ".." in Path(n).parts or ":" in Path(n).parts[0]:
                    raise ValueError(f"unsafe path in zip: {n}")
            zf.extractall(dest)
        done.write_text(str(p))
    return dest


def _split_member(path: str | Path) -> tuple[Path, Optional[str]]:
    s = str(path)
    if ZIP_MEMBER_SEP in s:
        z, m = s.split(ZIP_MEMBER_SEP, 1)
        return Path(z).expanduser(), m.strip("/\\") or None
    return Path(s).expanduser(), None


def _pick(sources, member: Optional[str], where: str):
    if member is None:
        return sources
    names = [(a.recording_name(p), p, a) for p, a in sources]
    exact = [(p, a) for n, p, a in names if n == member]
    hits = exact or [(p, a) for n, p, a in names if n.endswith(member)]
    if len(hits) != 1:
        raise FileNotFoundError(f"{member!r} matches {len(hits)} recordings in {where}; available: "
                                + ", ".join(n for n, _, _ in names))
    return hits


def resolve_recordings(path: str | Path, recordings_dir: Path, depth_units: str = "auto", fmt: str = "auto",
                       opts=None) -> list[Recording]:
    """Any supported input -> normalised :class:`Recording` objects.

    ``path`` may be a recording folder (any adapter format), a video/.bag/.svo/.mkv file, a folder
    or .zip holding several recordings, ``archive.zip::<name>`` / ``folder::<name>`` to pick one
    (exact name, or an unambiguous suffix), or a bare name of a recording already extracted into
    the workspace. Non-native inputs are converted once into ``<recordings_dir>/_normalised/``.
    """
    from .adapters import InputOptions, find_sources, normalise
    opts = opts or InputOptions(depth_units=depth_units)
    p, member = _split_member(path)
    if p.suffix.lower() == ".zip":
        root = _extract_zip(p, recordings_dir)
    elif p.exists():
        root = p
    else:
        root = None
    if root is not None:
        sources = find_sources(root, fmt)
        if not sources:
            raise FileNotFoundError(f"no supported recording found in {p}")
        sources = _pick(sources, member, p.name)
    else:
        if member is not None:
            raise FileNotFoundError(f"{p} not found")
        cands = []
        if recordings_dir.exists():
            for q in sorted(recordings_dir.iterdir()):
                if q.is_dir() and not q.name.startswith("_normalised"):
                    cands += find_sources(q, fmt)
        cands = [(q, a) for q, a in cands if a.recording_name(q) == p.name]
        if not cands:
            raise FileNotFoundError(f"recording {path} not found (not a path, and not in {recordings_dir})")
        if len(cands) > 1:
            raise FileNotFoundError(f"{p.name} is ambiguous in {recordings_dir}: {[str(c) for c, _ in cands]}")
        sources = cands
    cache = recordings_dir / "_normalised"
    return [Recording(normalise(q, a, cache, opts), depth_units) for q, a in sources]


def resolve_recording(path: str | Path, recordings_dir: Path, depth_units: str = "auto", fmt: str = "auto",
                      opts=None) -> Recording:
    """Exactly one recording (the base walkthrough). Multi-recording inputs need ``::name``."""
    recs = resolve_recordings(path, recordings_dir, depth_units, fmt, opts)
    if len(recs) != 1:
        p, _ = _split_member(path)
        names = ", ".join(r.name for r in recs)
        raise ValueError(f"{p.name} holds {len(recs)} recordings; pick one with "
                         f"'{p}{ZIP_MEMBER_SEP}<name>'. Available: {names}")
    return recs[0]
