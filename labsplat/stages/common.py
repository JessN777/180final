"""Helpers shared by stages: scale+clean pipeline, nerfstudio dataset writers, registry."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..clean import clean_model
from ..colmap_io import Model
from ..config import Config
from ..depth_scale import ScaleResult, find_offset, metric_scale
from ..geometry import Sim3
from ..plyio import write_points_ply
from ..recording import Recording, frame_index
from ..runtime import link_or_copy, now_iso
from ..splat_frame import (APPLIED_TRANSFORM, DataparserTransform, colmap_to_ns_c2w, splat_c2w, write_transforms)


def scale_and_clean(model: Model, rec: Recording, cfg: Config, log: Callable[..., None],
                    expect_metric: bool = False, name_to_index=None,
                    metres_per_unit: float = 1.0) -> tuple[Model, ScaleResult, dict]:
    """Stage 1 steps 4-6 (also used for clips with ``expect_metric=True``).

    1. rough scale so the 0.5 m clean threshold is in metres: sensor depth if the recording has it
       (offset search 0..max_offset, keep 0 unless clearly better), else the next source in
       ``scale.order`` (device poses, marker, user distance), else an assumed scale;
    2. neighbour clean;
    3. final scale on the cleaned model; applied unless ``expect_metric`` or no real scale exists.

    ``metres_per_unit`` is used for ``expect_metric`` models that are not truly metric (unscaled base).
    """
    from ..scale import ScaleEstimate, non_depth_scale
    d = cfg.depth
    kw = dict(min_m=d.min_m, max_m=d.max_m, max_obs_per_image=d.max_obs_per_image, name_to_index=name_to_index)
    use_depth = rec.has_depth and "depth" in cfg.scale.order
    max_off = d.max_offset if rec.depth_paired == "index" else 0
    okw = dict(kw, margin=d.offset_margin)
    if expect_metric:
        mpu = metres_per_unit
    elif use_depth:
        rough = find_offset(model, rec, max_off, every=d.offset_search_every, **okw)
        mpu = rough.scale
        log("rough_scale", method="depth", scale=rough.scale, rel_mad=rough.rel_mad, offset=rough.offset)
    else:
        mpu = non_depth_scale(model, rec, cfg, log, name_to_index or frame_index).scale
    cl = clean_model(model, cfg.clean.window, cfg.clean.max_dev_m, metres_per_unit=mpu, min_track=cfg.clean.min_track)
    log("clean", dropped_images=len(cl.dropped_images), dropped_points=cl.dropped_points,
        max_dev_m=cl.max_dev * mpu)
    if use_depth:
        off = find_offset(model, rec, max_off, every=d.offset_search_every, **okw)
        final = metric_scale(model, rec, off.offset, **kw)
        final.per_offset = off.per_offset
        scale_dict = {"method": "depth", "metric": True, **final.to_dict()}
        log("scale", method="depth", scale=final.scale, rel_mad=final.rel_mad, offset=final.offset, n_obs=final.n_obs)
        metric = True
    elif expect_metric:
        final = ScaleResult(1.0, float("nan"), 0, 0, 0)
        scale_dict = {"method": "inherited", "metric": metres_per_unit == 1.0, "scale": 1.0, "offset": 0,
                      "rel_mad": float("nan")}
        metric = False
    else:
        est: ScaleEstimate = non_depth_scale(model, rec, cfg, log, name_to_index or frame_index)
        final = ScaleResult(est.scale, est.spread, est.n, len(model.images), 0)
        scale_dict = est.to_dict()
        metric = est.metric
        log("scale", method=est.method, scale=est.scale, metric=est.metric)
    if not expect_metric and metric:
        model.apply_sim3(Sim3(final.scale, np.eye(3), np.zeros(3)))
    stats = {"clean": {"dropped_images": cl.dropped_images, "dropped_points": cl.dropped_points,
                       "threshold_m": cfg.clean.max_dev_m, "max_dev_m": cl.max_dev * mpu},
             "scale": scale_dict,
             "metric": bool(metric) if not expect_metric else scale_dict["metric"],
             "metres_per_unit": 1.0 if metric else (mpu if not expect_metric else metres_per_unit)}
    return model, final, stats


def _model_cameras(model: Model) -> dict:
    from ..camera import camera_from_colmap
    return {cid: camera_from_colmap(c) for cid, c in model.cameras.items()}


def write_base_dataset(model: Model, rec: Recording, out: Path, depth_offset: int, extra: Optional[dict] = None,
                       image_dir: Optional[Path] = None, raw_model: Optional[Model] = None) -> dict:
    """nerfstudio dataset for the base walkthrough, written like ns-process-data (applied_transform A).

    Intrinsics come from ``model`` (estimated or fixed, one per camera). ``image_dir`` and
    ``raw_model`` are set when the images were undistorted (raw_model has the original cameras)."""
    out.mkdir(parents=True, exist_ok=True)
    link_or_copy(image_dir or rec.color_dir, out / "images")
    cams = _model_cameras(model)
    frames = [(f"images/{im.name}", colmap_to_ns_c2w(im.R, im.tvec, apply_A=True), cams[im.camera_id])
              for im in model.sorted_images()]
    xyz, rgb = model.points_xyz_rgb()
    A = APPLIED_TRANSFORM
    write_points_ply(out / "sparse_pc.ply", xyz @ A[:, :3].T + A[:, 3], rgb)
    write_transforms(out / "transforms.json", None, frames, ply_file_path="sparse_pc.ply", applied_transform=A)
    meta = {"kind": "base", "recording": str(rec.root), "depth_offset": depth_offset,
            "frames": {fp: frame_index(fp) for fp, *_ in frames}, "created": now_iso(),
            **_undistort_meta(model, raw_model), **(extra or {})}
    (out / "labsplat_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _undistort_meta(model: Model, raw_model: Optional[Model]) -> dict:
    """Per-frame raw and undistorted cameras, so QC can warp sensor depth onto the undistorted grid."""
    if raw_model is None:
        return {"undistorted": False}
    raw = _model_cameras(raw_model)
    und = _model_cameras(model)
    rb = raw_model.image_by_name()
    return {"undistorted": True,
            "cameras_raw": {im.name: raw[rb[im.name].camera_id].to_dict() for im in model.images.values()
                            if im.name in rb},
            "cameras_undistorted": {im.name: und[im.camera_id].to_dict() for im in model.images.values()}}


def write_splat_frame_dataset(model: Model, rec: Recording, out: Path, dp: DataparserTransform, depth_offset: int,
                              seed_xyz_metric: Optional[np.ndarray] = None, seed_rgb: Optional[np.ndarray] = None,
                              extra: Optional[dict] = None, image_dir: Optional[Path] = None,
                              raw_model: Optional[Model] = None) -> dict:
    """Clip dataset written directly in the SPLAT FRAME (no applied_transform).

    Train with nerfstudio-data --orientation-method none --center-method none
    --auto-scale-poses False --load-3D-points True; then the exported splat lines up with the base.
    Images in ``model`` must be named like the recording's colour frames (NNNNNN.jpg).
    """
    out.mkdir(parents=True, exist_ok=True)
    if (out / "colmap").exists():
        raise RuntimeError(f"{out}/colmap exists: nerfstudio would apply a legacy applied_transform")
    src_dir = image_dir or rec.color_dir
    cams = _model_cameras(model) if model.cameras else {}
    frames = []
    for im in model.sorted_images():
        link_or_copy(src_dir / im.name, out / "images" / im.name)
        cam = cams.get(im.camera_id) or rec.camera_for(frame_index(im.name))
        frames.append((f"images/{im.name}", splat_c2w(im.R, im.tvec, dp), cam))
    if seed_xyz_metric is None:
        seed_xyz_metric, seed_rgb = model.points_xyz_rgb()
    write_points_ply(out / "seed_points.ply", dp.points(seed_xyz_metric), seed_rgb)
    write_transforms(out / "transforms.json", None, frames, ply_file_path="seed_points.ply")
    meta = {"kind": "splat_frame", "recording": str(rec.root), "depth_offset": depth_offset,
            "dataparser_transform": {"transform": dp.transform.tolist(), "scale": dp.scale},
            "frames": {fp: frame_index(fp) for fp, *_ in frames}, "created": now_iso(),
            **_undistort_meta(model, raw_model), **(extra or {})}
    (out / "labsplat_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


# ---------------------------------------------------------------------------
# cameras, matching, undistortion
# ---------------------------------------------------------------------------

def feature_groups(rec: Recording, prefix=None, known_override=None) -> list:
    """[(CameraModel, [image names])] for COLMAP feature extraction, one group per camera.

    ``prefix(idx) -> name`` renames frames (clips run); ``known_override`` replaces every camera
    (keyframes use the base map's estimated camera). A single group of the whole colour folder
    returns names=None (no image list needed)."""
    groups = rec.camera_groups()
    if prefix is None and len(groups) == 1 and known_override is None:
        return [(next(iter(rec.cameras.values())) if len(rec.cameras) == 1 else rec.cameras[next(iter(groups))], None)]
    out = []
    for key, paths in groups.items():
        names = [prefix(frame_index(p.name)) if prefix else p.name for p in paths]
        out.append((known_override or rec.cameras[key], names))
    return out


def choose_matcher(cfg: Config, ordered: bool, n_images: int) -> str:
    m = cfg.sfm.matcher
    if m != "auto":
        return m
    if ordered:
        return "sequential"
    return "exhaustive" if n_images <= cfg.sfm.exhaustive_max_images else "vocab_tree"


def run_matching(cm, db: Path, cfg: Config, matcher: str, seq_overlap: int, quadratic: bool, loop: bool,
                 vocab_num_images: int = 40) -> None:
    if matcher == "sequential":
        cm.sequential_matcher(db, seq_overlap, quadratic, loop, cfg.colmap.vocab_tree if loop else None)
    elif matcher == "exhaustive":
        cm.exhaustive_matcher(db)
    elif matcher == "vocab_tree":
        cm.vocab_tree_matcher(db, cfg.colmap.vocab_tree, vocab_num_images)
    else:
        raise ValueError(f"unknown matcher {matcher}")


def needs_undistort(model: Model, cfg: Config) -> bool:
    if cfg.sfm.undistort == "never":
        return False
    if cfg.sfm.undistort == "always":
        return True
    return any(c.has_distortion for c in _model_cameras(model).values())


def undistort_for_training(cm, image_path: Path, model_dir: Path, out: Path) -> tuple[Model, Path]:
    """``colmap image_undistorter`` -> (pinhole model, undistorted image dir)."""
    from ..colmap_io import read_model
    cm.image_undistorter(image_path, model_dir, out)
    sp = out / "sparse"
    if (sp / "0").exists():
        sp = sp / "0"
    return read_model(sp), out / "images"


# ---------------------------------------------------------------------------
# registry of placed clips (append-only: one file per placement)
# ---------------------------------------------------------------------------

def register_clip(cfg: Config, clip: str, status: str, model_dir: Path, recording: Path, depth_offset: int,
                  run_dir: Path, dataset: Optional[Path], stats: dict) -> Path:
    """status: aligned | roughly_aligned | standalone_not_aligned | failed"""
    cfg.registry_dir.mkdir(parents=True, exist_ok=True)
    rec = {"clip": clip, "status": status, "model_dir": str(model_dir), "recording": str(recording),
           "depth_offset": depth_offset, "run_dir": str(run_dir), "dataset": str(dataset) if dataset else None,
           "stats": stats, "time": now_iso()}
    p = cfg.registry_dir / f"{clip}__{Path(run_dir).name}.json"
    p.write_text(json.dumps(rec, indent=2, default=str))
    return p


def latest_registry(cfg: Config) -> dict[str, dict]:
    """clip -> newest registry record."""
    out: dict[str, dict] = {}
    if not cfg.registry_dir.exists():
        return out
    for p in sorted(cfg.registry_dir.glob("*.json")):
        r = json.loads(p.read_text())
        if r["clip"] not in out or r["time"] >= out[r["clip"]]["time"]:
            out[r["clip"]] = r
    return out


def clip_name(rec: Recording) -> str:
    return rec.name
