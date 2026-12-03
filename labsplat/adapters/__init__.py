"""Input adapters: turn any supported source into a normalised recording.

Adding a format: subclass :class:`Adapter`, implement ``detect`` (score > 0 when the path is
yours) and ``materialise`` (call ``w.set_camera`` then ``w.add_frame`` per frame), and add the
class to ``ADAPTERS``. See README "Adding an input adapter".
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from .base import Adapter, AdapterError, InputOptions, MissingDependency, RecordingWriter
from .files import GenericRGBDAdapter, ImagesAdapter, NativeAdapter, VideoAdapter
from .mobile import PolycamAdapter, Record3DAdapter, StrayAdapter
from .sdk import KinectAdapter, RealSenseAdapter, ZedAdapter

ADAPTERS: list[type[Adapter]] = [NativeAdapter, Record3DAdapter, PolycamAdapter, StrayAdapter, RealSenseAdapter,
                                 ZedAdapter, KinectAdapter, GenericRGBDAdapter, VideoAdapter, ImagesAdapter]
BY_NAME = {a.name: a for a in ADAPTERS}

__all__ = ["ADAPTERS", "BY_NAME", "Adapter", "AdapterError", "InputOptions", "MissingDependency", "RecordingWriter",
           "detect", "find_sources", "normalise"]


def detect(path: Path, fmt: str = "auto") -> Optional[type[Adapter]]:
    path = Path(path)
    if fmt not in ("auto", "", None):
        if fmt not in BY_NAME:
            raise ValueError(f"unknown --format {fmt!r}; choose from {sorted(BY_NAME)}")
        return BY_NAME[fmt]
    best, score = None, 0
    for a in ADAPTERS:
        try:
            s = a.detect(path)
        except OSError:
            s = 0
        if s > score:
            best, score = a, s
    return best


def find_sources(root: Path, fmt: str = "auto", max_depth: int = 4) -> list[tuple[Path, type[Adapter]]]:
    """Every recording at or below ``root``; a claimed path is not searched further.

    With a forced ``fmt``, paths that format recognises are collected; if none is found, ``root``
    itself is used with that format (the user said so)."""
    root = Path(root)
    forced = fmt not in ("auto", "", None)
    if forced and fmt not in BY_NAME:
        raise ValueError(f"unknown --format {fmt!r}; choose from {sorted(BY_NAME)}")
    found = _walk(root, BY_NAME[fmt] if forced else None, max_depth)
    if not found and forced and root.exists():
        return [(root, BY_NAME[fmt])]
    return found


def _walk(p: Path, only: Optional[type[Adapter]], depth: int) -> list[tuple[Path, type[Adapter]]]:
    a = (only if only is not None and only.detect(p) > 0 else None) if only is not None else detect(p)
    if a is not None:
        return [(p, a)]
    out = []
    if p.is_dir() and depth > 0:
        for child in sorted(p.iterdir(), key=lambda q: q.name):
            if child.name.startswith((".", "_normalised")) or child.name.endswith(".partial"):
                continue
            out += _walk(child, only, depth - 1)
    return out


def normalise(src: Path, adapter: type[Adapter], cache_dir: Path, opts: InputOptions) -> Path:
    """Return the normalised recording folder for ``src`` (cached; rebuilt if the source changed)."""
    src = Path(src)
    if adapter.in_place:
        return src
    stat = src.stat()
    sig = {"src": str(src.resolve()), "adapter": adapter.name, "mtime": int(stat.st_mtime), "size": stat.st_size}
    name = adapter.recording_name(src)
    out = cache_dir / name
    marker = out / ".materialised"
    if marker.exists():
        try:
            old = json.loads(marker.read_text())
        except json.JSONDecodeError:
            old = {}
        if old == sig:
            return out
        if old.get("src") != sig["src"]:   # same name, different source -> separate folder
            out = cache_dir / f"{name}_{hashlib.sha1(sig['src'].encode()).hexdigest()[:6]}"
            if (out / ".materialised").exists() and json.loads((out / ".materialised").read_text()) == sig:
                return out
    cache_dir.mkdir(parents=True, exist_ok=True)
    w = RecordingWriter(out, opts)
    adapter.materialise(src, w, opts)
    return w.finish(sig)
