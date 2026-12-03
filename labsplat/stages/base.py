"""Stage 1 (base map) + stage 2 dataset: walkthrough -> metric COLMAP model -> nerfstudio dataset.

Run dir layout::

    runs/base_<stamp>/
      STATUS  config.yaml  inputs.json  logs/
      database.db
      sparse/glomap/<k>/     raw GLOMAP output (all models)
      sparse/raw/            largest model, untouched
      sparse/metric/         cleaned + scaled (metres)   <- "the base model"
      base_stats.json        scale, rel. MAD, depth offset, clean report
      ns_data/               transforms.json (+applied_transform), sparse_pc.ply, images -> recording/color
"""
from __future__ import annotations

from pathlib import Path

from ..colmap_io import largest_model, read_model, write_model
from ..colmap_run import Colmap
from ..config import Config, dump_config
from ..depth_scale import metric_scale
from ..recording import resolve_recording
from ..runtime import Run, guard_not_inside
from .common import (choose_matcher, feature_groups, needs_undistort, run_matching, scale_and_clean,
                     undistort_for_training, write_base_dataset)


def run_base(cfg: Config, recording: str, run_dir: Path) -> Path:
    from ..adapters import InputOptions
    run = Run(run_dir, "base")
    rec = resolve_recording(recording or cfg.base_recording, cfg.recordings_dir, cfg.depth.units,
                            cfg.input.format, InputOptions.from_config(cfg))
    guard_not_inside(run_dir, [rec.root])
    if not (run_dir / "config.yaml").exists():
        dump_config(cfg, run_dir / "config.yaml")
        run.write_json("inputs.json", {"recording": str(rec.root), "intrinsics": rec.intr.__dict__,
                                       "cameras": {k: c.to_dict() for k, c in rec.cameras.items()},
                                       "has_depth": rec.has_depth, "depth_m_per_unit": rec.depth_scale,
                                       "n_color_frames": len(rec.color_frames())})
    run.log("init", "recording", path=rec.root, frames=len(rec.color_frames()), cameras=len(rec.cameras),
            intrinsics_known=rec.intrinsics_known, depth=rec.has_depth, ordered=rec.ordered)
    db = run_dir / "database.db"
    cm = None

    def colmap(bin_=None):
        return Colmap(bin_ or cfg.colmap.bin, run, cfg.colmap.use_gpu, cfg.colmap.num_threads, cfg.colmap.extra_env)

    with run.step("features") as s:
        if s.todo:
            cm = colmap()
            groups = feature_groups(rec)
            cm.extract_groups(db, rec.color_dir, groups, cfg.sfm.max_num_features, run_dir / "lists")
            s.info["camera_groups"] = len(groups)
    matcher = choose_matcher(cfg, rec.ordered, len(rec.color_frames()))
    with run.step("seq_match" if matcher == "sequential" else f"match_{matcher}") as s:
        if s.todo:
            cm = cm or colmap()
            run_matching(cm, db, cfg, matcher, cfg.sfm.seq_overlap, cfg.sfm.quadratic_overlap, cfg.sfm.loop_detection)
            s.info["matcher"] = matcher
    with run.step("global_mapper") as s:
        if s.todo:
            colmap(cfg.colmap.global_bin).global_mapper(db, rec.color_dir, run_dir / "sparse" / "glomap",
                                                        refine_intrinsics=not rec.intrinsics_known)
    with run.step("select_largest") as s:
        if s.todo:
            path, model, sizes = largest_model(run_dir / "sparse" / "glomap")
            write_model(model, run_dir / "sparse" / "raw")
            s.info.update({"chosen": str(path), "registered": len(model.images), "models": sizes,
                           "colour_frames": len(rec.color_frames())})
            if not rec.intrinsics_known:
                s.info["estimated_cameras"] = {str(cid): [round(float(x), 4) for x in c.params]
                                               for cid, c in model.cameras.items()}
    with run.step("scale_clean") as s:
        if s.todo:
            model = read_model(run_dir / "sparse" / "raw")
            model, res, stats = scale_and_clean(model, rec, cfg, lambda ev, **kv: run.log("scale_clean", ev, **kv))
            if rec.has_depth and stats["scale"]["method"] == "depth":
                check = metric_scale(model, rec, res.offset, cfg.depth.min_m, cfg.depth.max_m)
                stats["post_check"] = check.to_dict()
            stats["registered_after_clean"] = len(model.images)
            stats["points_after_clean"] = len(model.points3D)
            write_model(model, run_dir / "sparse" / "metric")
            run.write_json("base_stats.json", stats)
            s.info.update({"method": stats["scale"]["method"], "metric": stats["metric"], "scale": res.scale,
                           "offset": stats["scale"].get("offset", 0),
                           "post_check": stats.get("post_check", {}).get("scale", float("nan"))})
            if not stats["metric"]:
                run.log("scale_clean", "WARNING", msg="no real-world scale: the map and every splat are in arbitrary units")
    with run.step("dataset") as s:
        if s.todo:
            model = read_model(run_dir / "sparse" / "metric")
            stats = run.read_json("base_stats.json")
            image_dir, raw = None, None
            if needs_undistort(model, cfg):
                raw = model
                model, image_dir = undistort_for_training(colmap(), rec.color_dir, run_dir / "sparse" / "metric",
                                                          run_dir / "undistorted")
                s.info["undistorted"] = True
            write_base_dataset(model, rec, run_dir / "ns_data", stats["scale"].get("offset", 0),
                               extra={"base_run": str(run_dir), "metric_model": str(run_dir / "sparse" / "metric"),
                                      "metric": stats["metric"]},
                               image_dir=image_dir, raw_model=raw)
            s.info["frames"] = len(model.images)
    with run.step("finished") as s:
        pass
    run.log("next", "hint", cmd=f"labsplat train base {run_dir}")
    return run_dir
