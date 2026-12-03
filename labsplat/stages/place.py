"""Stage 4: `labsplat place` -- depth-based placement of low-parallax clips.

Reads the database of a clips run (stage 3 already extracted and matched the clip frames
together with the base keyframes), uses base keyframes and already placed clips as known
poses, and writes per-clip models + datasets.

Run dir layout::

    runs/place_<stamp>/
      offsets.json  place_report.json  validation.json (optional)
      clips/<clip>/sparse/      cameras+images (metres; base frame, or own frame if standalone)
      clips/<clip>/ns_data/     transforms.json (splat frame / own frame) + depth seed points
      render_check/<clip>.jpg   base splat rendered from the placed cameras | photo  (needs gsplat)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..colmap_io import Camera, Database, Image, Model, read_model, write_model
from ..config import Config, dump_config
from ..depth_place import Frame, PlaceProblem, choose_offsets, compare_poses, depth_seed_points, place
from ..geometry import rotmat_to_qvec
from ..recording import Recording, frame_index, frame_name
from ..runtime import Run, guard_not_inside, resolve_run
from ..splat_frame import DataparserTransform
from .clips import BaseContext, cl_name
from .common import (latest_registry, needs_undistort, register_clip, undistort_for_training,
                     write_splat_frame_dataset)
from ..camera import camera_from_colmap


def poses_model(rec: Recording, poses: dict[str, tuple[np.ndarray, np.ndarray]], cam_for=None) -> Model:
    """Cameras + posed images (no points). ``cam_for(name) -> CameraModel`` (default: the recording's)."""
    m = Model()
    cam_ids: dict[tuple, int] = {}
    for k, name in enumerate(sorted(poses), start=1):
        cam = cam_for(name) if cam_for else rec.camera_for(frame_index(name))
        key = cam.group_key()
        if key not in cam_ids:
            cid = len(cam_ids) + 1
            cam_ids[key] = cid
            m.cameras[cid] = Camera(cid, cam.model, cam.width, cam.height, cam.params.copy())
        R, t = poses[name]
        m.images[k] = Image(k, rotmat_to_qvec(R), np.asarray(t, float), cam_ids[key], name)
    return m


def frame_cameras(base: BaseContext, dbrun: Path, db: Database) -> dict[int, "CameraModel"]:
    """Best available camera per database image: the base map's for keyframes, the clips run's
    estimate where the mapper refined one, else the database prior."""
    from ..camera import camera_from_colmap
    from ..colmap_io import find_models
    cams = {cid: camera_from_colmap(c) for cid, c in db.cameras().items()}
    aligned = dbrun / "sparse" / "aligned"
    if find_models(aligned):
        for cid, c in read_model(aligned).cameras.items():
            cams[cid] = camera_from_colmap(c)
    out = {}
    base_by_name = base.model.image_by_name()
    for name, (iid, cid) in db.images().items():
        cam = cams.get(cid)
        if name.startswith("kf_"):
            b = base_by_name.get(name[3:])
            if b is not None:
                cam = base.camera(b.camera_id)
        out[iid] = cam
    return out


def build_problem(cfg: Config, base: BaseContext, dbrun: Path, targets: set[str], db: Database, log):
    mapping = json.loads((dbrun / "images_map.json").read_text())
    clip_recs = {c: Recording(Path(p), cfg.depth.units)
                 for c, p in json.loads((dbrun / "inputs.json").read_text())["clips"].items()}
    missing = targets - set(clip_recs)
    if missing:
        raise ValueError(f"clips {sorted(missing)} are not in {dbrun} (stage 3 must extract/match them first)")
    registry = latest_registry(cfg)
    known_clip_poses: dict[str, dict[str, tuple]] = {}
    known_clip_recs: dict[str, tuple[Recording, int]] = {}
    for c, r in registry.items():
        if c in targets or r["status"] != "aligned" or c not in clip_recs:
            continue
        m = read_model(Path(r["model_dir"]))
        known_clip_poses[c] = {cl_name(c, frame_index(im.name)): (im.R, im.tvec) for im in m.images.values()}
        known_clip_recs[c] = (clip_recs[c], int(r.get("depth_offset", 0)))
    base_poses = {im.name: (im.R, im.tvec) for im in base.model.images.values()}
    ids = db.images()
    cams = frame_cameras(base, dbrun, db)
    frames: dict[int, Frame] = {}
    for name, info in mapping.items():
        if name not in ids:
            continue
        iid = ids[name][0]
        idx = info["index"]
        if info["kind"] == "kf":
            pose = base_poses.get(frame_name(idx))
            if pose is None:
                continue
            rec, off, clip = base.rec, base.offset, None
        elif info["clip"] in targets:
            rec, off, clip, pose = clip_recs[info["clip"]], 0, info["clip"], None
        elif info["clip"] in known_clip_poses:
            pose = known_clip_poses[info["clip"]].get(name)
            if pose is None:
                continue
            rec, off = known_clip_recs[info["clip"]]
            clip = info["clip"]
        else:
            continue
        frames[iid] = Frame(iid, name, clip, idx, cams.get(iid) or rec.camera_for(idx),
                            (lambda k, rec=rec, idx=idx: rec.load_depth_m(idx, k)), off, pose)
    kp_cache: dict[int, np.ndarray] = {}

    def keypoints(i):
        if i not in kp_cache:
            kp_cache[i] = db.keypoints(i)
        return kp_cache[i]

    pairs = [(a, b, m) for a, b, m in db.two_view_geometries(cfg.place.min_pair_inliers)
             if a in frames and b in frames]
    log("problem", frames=len(frames), targets=",".join(sorted(targets)), known_clips=len(known_clip_poses),
        pairs=len(pairs))
    return PlaceProblem(frames, keypoints, pairs, targets), clip_recs


def _as_cam(K, rec: Recording, name: str):
    from ..camera import CameraModel
    if isinstance(K, CameraModel):
        return K
    return rec.camera_for(frame_index(name))


def _place_without_depth(cfg: Config, base: BaseContext, dbrun: Path, db: Database, targets: set[str],
                         clip_recs: dict, run: Run, run_dir: Path, log) -> dict:
    """2D-3D registration of clips without depth against the clips run's triangulated base points."""
    from ..colmap_io import find_models
    from ..register2d3d import RegFrame, RegProblem, classify, register
    pc = cfg.place
    src = next((d for d in (dbrun / "sparse" / "aligned", dbrun / "sparse" / "triangulated") if find_models(d)), None)
    if src is None:
        raise FileNotFoundError(f"{dbrun} has no triangulated model to register against")
    model = read_model(src)
    mapping = json.loads((dbrun / "images_map.json").read_text())
    drop = [iid for iid, im in model.images.items() if mapping.get(im.name, {}).get("clip") in targets]
    model.remove_images(drop)
    model.filter_points(2)
    cams = frame_cameras(base, dbrun, db)
    ids = db.images()
    frames: dict[int, RegFrame] = {}
    for iid, im in model.images.items():
        info = mapping.get(im.name, {})
        frames[iid] = RegFrame(iid, im.name, None, info.get("index", -1), cams[iid], (im.R, im.tvec),
                               im.point3D_ids.copy())
    for name, info in mapping.items():
        if info.get("clip") in targets and name in ids:
            iid = ids[name][0]
            frames[iid] = RegFrame(iid, name, info["clip"], info["index"], cams[iid])
    points = {pid: p.xyz.copy() for pid, p in model.points3D.items()}
    kp_cache: dict[int, np.ndarray] = {}

    def keypoints(i):
        if i not in kp_cache:
            kp_cache[i] = db.keypoints(i)
        return kp_cache[i]
    pairs = [(a, b, m) for a, b, m in db.two_view_geometries(pc.min_pair_inliers) if a in frames and b in frames]
    prob = RegProblem(frames, points, keypoints, pairs, set(targets))
    n_before = set(points)
    if pc.no_depth_backend == "colmap":
        info = _register_colmap(cfg, run, dbrun, src, model, prob, run_dir)
    else:
        info = register(prob, pc.pnp_px, pc.pnp_iters, pc.reg_min_inliers, pc.reg_rounds, log=log)
    results = classify(prob, info, pc)
    out = {}
    for c, r in results.items():
        st = {**r.stats(), "method": f"2d3d_{pc.no_depth_backend}", "offset": 0}
        cdir = run_dir / "clips" / c
        if r.poses:
            named = {frame_name(frames[f].index): p for f, p in r.poses.items()}
            cam_of = {frame_name(frames[f].index): frames[f].cam for f in r.poses}
            write_model(poses_model(clip_recs[c], named, lambda n, cam_of=cam_of: cam_of[n]), cdir / "sparse")
            # seed points: new points triangulated from this clip's frames
            new_ids = set()
            for f in r.poses:
                new_ids |= {int(p) for p in frames[f].point_ids if p >= 0}
            pts = np.array([points[p] for p in new_ids if p in points]) if new_ids else np.zeros((0, 3))
            cdir.mkdir(parents=True, exist_ok=True)
            np.save(cdir / "reg_points.npy", pts)
            st["seed_points"] = int(len(pts))
        elif r.status == "failed":
            sa = _standalone_sfm(cfg, run, dbrun, c, cdir)
            if sa is not None:
                st.update(sa)
        out[c] = st
        log("clip", clip=c, status=st["status"], placed=f"{st['n_placed']}/{st['n_frames']}",
            reproj_px=st.get("reproj_px_median"))
    return out


def _register_colmap(cfg, run, dbrun, src_dir, model, prob, run_dir) -> dict:
    """COLMAP backend: image_registrator + point_triangulator rounds on the base model."""
    from ..colmap_io import write_model as _wm
    from ..colmap_run import Colmap
    cm = Colmap(cfg.colmap.bin, run, cfg.colmap.use_gpu, cfg.colmap.num_threads, cfg.colmap.extra_env)
    cur = run_dir / "reg" / "input"
    _wm(model, cur)
    for k in range(cfg.place.reg_rounds):
        reg = run_dir / "reg" / f"r{k}_registered"
        cm.image_registrator(dbrun / "database.db", cur, reg, step=f"register_{k}")
        tri = run_dir / "reg" / f"r{k}_triangulated"
        cm.point_triangulator(dbrun / "database.db", dbrun / "images", reg, tri, step=f"triangulate_{k}")
        cur = tri
    final = read_model(cur)
    info = {}
    for iid, im in final.images.items():
        f = prob.frames.get(iid)
        if f is None or f.clip not in prob.targets:
            continue
        f.pose = (im.R, im.tvec)
        f.point_ids = im.point3D_ids.copy()
        errs = []
        for k, pid in enumerate(im.point3D_ids):
            if pid >= 0 and int(pid) in final.points3D:
                Xc = im.R @ final.points3D[int(pid)].xyz + im.tvec
                if Xc[2] > 0:
                    errs.append(np.linalg.norm(f.cam.project(Xc[None])[0] - im.xys[k]))
        info[iid] = {"round": -1, "inliers": len(errs), "reproj_px": float(np.median(errs)) if errs else float("nan")}
    for pid, p in final.points3D.items():
        prob.points[pid] = p.xyz
    return info


def _standalone_sfm(cfg, run, dbrun, clip, cdir) -> Optional[dict]:
    """No overlap with the map: try SfM on the clip alone (needs parallax). Unscaled, own frame."""
    import shutil as _sh
    from ..colmap_io import largest_model
    if not _sh.which(cfg.colmap.bin) and not Path(cfg.colmap.bin).exists():
        return {"reason": "cannot place: no overlap with the map, and COLMAP is unavailable for standalone SfM"}
    from ..colmap_run import Colmap
    names = sorted(p.name for p in (dbrun / "images").glob(f"{cl_name(clip, 0)[:-10]}*.jpg"))
    lst = cdir / "standalone_images.txt"
    cdir.mkdir(parents=True, exist_ok=True)
    lst.write_text("\n".join(names) + "\n")
    cm = Colmap(cfg.colmap.bin, run, cfg.colmap.use_gpu, cfg.colmap.num_threads, cfg.colmap.extra_env)
    try:
        cm.mapper(dbrun / "database.db", dbrun / "images", None, cdir / "standalone_sfm", fix_existing=False,
                  step=f"standalone_{clip}", refine_intrinsics=True, image_list=lst)
        _, m, _ = largest_model(cdir / "standalone_sfm")
    except Exception as e:  # noqa: BLE001
        return {"reason": f"cannot place: no overlap with the map and SfM failed ({type(e).__name__})"}
    if len(m.images) < cfg.place.accept_min_anchored:
        return {"reason": "cannot place: no overlap with the map and too little parallax for SfM"}
    prefix = cl_name(clip, 0)[:-10]
    for im in m.images.values():
        im.name = im.name[len(prefix):]
    write_model(m, cdir / "sparse")
    return {"status": "standalone_not_aligned", "n_placed": len(m.images),
            "reason": "no overlap with the map; built standalone by SfM (no real-world scale)"}


def run_place(cfg: Config, db_run: str, clips: list[str], run_dir: Path, validate_against: Optional[str] = None,
              offsets: Optional[dict[str, int]] = None, render: bool = True) -> Path:
    run = Run(run_dir, "place")
    base = BaseContext(cfg)
    dbrun = resolve_run(cfg.runs_dir, "clips", db_run)
    guard_not_inside(run_dir, base.protected() + [dbrun])
    targets = set(clips)
    val_truth = None
    if validate_against:
        reg = latest_registry(cfg).get(validate_against)
        if reg is None or reg["status"] != "aligned":
            raise ValueError(f"--validate-against {validate_against}: needs a clip placed correctly by stage 3")
        vm = read_model(Path(reg["model_dir"]))
        val_truth = {im.name: (im.R, im.tvec) for im in vm.images.values()}
        targets.add(validate_against)
    if not (run_dir / "config.yaml").exists():
        dump_config(cfg, run_dir / "config.yaml")
        run.write_json("inputs.json", {"db_run": str(dbrun), "clips": sorted(targets),
                                       "validate_against": validate_against, "offsets": offsets or {}})
    lg = lambda step: (lambda ev, **kv: run.log(step, ev, **kv))  # noqa: E731
    with Database(dbrun / "database.db") as db:
        prob, clip_recs = build_problem(cfg, base, dbrun, targets, db, lg("problem"))
        # depth placement needs sensor depth AND a metric base; everything else uses 2D-3D registration
        depth_targets = {c for c in targets if clip_recs[c].has_depth and base.metric}
        reg_targets = targets - depth_targets
        prob.targets = depth_targets
        run.log("problem", "methods", depth=",".join(sorted(depth_targets)) or "-",
                registration=",".join(sorted(reg_targets)) or "-")
        with run.step("offsets") as s:
            if s.todo:
                offs = choose_offsets(prob, cfg.place, cfg.depth.max_offset,
                                      {c: v for c, v in (offsets or {}).items() if c in depth_targets}, log=lg("offsets"))
                for c in depth_targets:
                    if clip_recs[c].depth_paired != "index":
                        offs[c] = 0      # adapter already paired depth by timestamp / SDK alignment
                run.write_json("offsets.json", offs)
        offs = run.read_json("offsets.json")
        for f in prob.frames.values():
            if f.clip in depth_targets:
                f.offset = int(offs.get(f.clip, 0))
        with run.step("solve") as s:
            if s.todo:
                report = {"groups": [], "n_anchors": 0, "n_edges": 0, "solver": [], "clips": {},
                          "metric": base.metric}
                if depth_targets:
                    res = place(prob, cfg.place, log=lg("solve"))
                    report.update({"groups": res.groups, "n_anchors": res.n_anchors, "n_edges": res.n_edges,
                                   "solver": res.solver})
                    for c, r in res.clips.items():
                        report["clips"][c] = {**r.stats(), "method": "depth_pnp"}
                        named = {frame_name(prob.frames[f].index): p for f, p in r.poses.items()}
                        if named:
                            cam_of = {frame_name(prob.frames[f].index): prob.frames[f].K for f in r.poses}
                            write_model(poses_model(clip_recs[c], named,
                                                    lambda n, cam_of=cam_of: _as_cam(cam_of[n], clip_recs[c], n)),
                                        run_dir / "clips" / c / "sparse")
                if reg_targets:
                    report["clips"].update(_place_without_depth(cfg, base, dbrun, db, reg_targets, clip_recs, run,
                                                                run_dir, lg("solve")))
                run.write_json("place_report.json", report)
                s.info["statuses"] = ",".join(f"{c}:{st['status']}" for c, st in report["clips"].items())
    report = run.read_json("place_report.json")
    if val_truth is not None:
        with run.step("validate") as s:
            if s.todo:
                m = read_model(run_dir / "clips" / validate_against / "sparse")
                est = {im.name: (im.R, im.tvec) for im in m.images.values()}
                cmp = compare_poses(est, val_truth)
                run.write_json("validation.json", {"clip": validate_against, **cmp})
                s.info.update(cmp)
    try:
        dp_base = BaseContext(cfg).dp
    except FileNotFoundError:
        dp_base = None
    with run.step("datasets") as s:
        if s.todo:
            written = []
            for c, st in report["clips"].items():
                if c == validate_against or st["status"] == "failed":
                    continue
                rec = clip_recs[c]
                cdir = run_dir / "clips" / c
                m = read_model(cdir / "sparse")
                sc = cfg.place.seed
                if rec.has_depth:
                    poses, pframes = {}, {}
                    cams = {cid: camera_from_colmap(cc) for cid, cc in m.cameras.items()}
                    for im in m.images.values():
                        idx = frame_index(im.name)
                        pframes[im.id] = Frame(im.id, im.name, c, idx, cams[im.camera_id],
                                               (lambda k, idx=idx: rec.load_depth_m(idx, k)), st["offset"])
                        poses[im.id] = (im.R, im.tvec)
                    P, C = depth_seed_points(poses, pframes, lambda fr: rec.load_color(fr.index), sc.every,
                                             sc.stride, sc.voxel_m, cfg.place.depth_min_m, cfg.place.depth_max_m)
                elif (cdir / "reg_points.npy").exists():
                    P = np.load(cdir / "reg_points.npy").reshape(-1, 3)
                    C = np.full((len(P), 3), 128, np.uint8)
                else:
                    P, C = m.points_xyz_rgb()
                if len(P) == 0:   # nerfstudio needs some seed; fall back to the base points near the cameras
                    xyz, rgb = base.model.points_xyz_rgb()
                    cen = np.stack([im.center for im in m.images.values()])
                    near = np.min(np.linalg.norm(xyz[:, None] - cen[None], axis=2), axis=1) < 3.0 / base.mpu
                    P, C = xyz[near], rgb[near]
                if st["status"] == "standalone_not_aligned":
                    dp = DataparserTransform.identity()
                elif dp_base is not None:
                    dp = dp_base
                else:
                    run.log("datasets", "deferred", clip=c, reason="no trained base yet")
                    register_clip(cfg, c, st["status"], cdir / "sparse", rec.root, st["offset"], run_dir, None, st)
                    continue
                image_dir, raw = None, None
                if needs_undistort(m, cfg):
                    from ..colmap_run import Colmap
                    raw = m
                    m, image_dir = undistort_for_training(
                        Colmap(cfg.colmap.bin, run, cfg.colmap.use_gpu, cfg.colmap.num_threads, cfg.colmap.extra_env),
                        rec.color_dir, cdir / "sparse", cdir / "undistorted")
                write_splat_frame_dataset(m, rec, cdir / "ns_data", dp, st["offset"], P, C,
                                          extra={"clip": c, "status": st["status"], "place_run": str(run_dir),
                                                 "metric": base.metric and st["status"] != "standalone_not_aligned"
                                                 or (st["status"] == "standalone_not_aligned" and rec.has_depth)},
                                          image_dir=image_dir, raw_model=raw)
                register_clip(cfg, c, st["status"], cdir / "sparse", rec.root, st["offset"], run_dir,
                              cdir / "ns_data", st)
                written.append(c)
                run.log("datasets", "clip", clip=c, status=st["status"], seeds=len(P))
            s.info["written"] = ",".join(written)
    if render:
        with run.step("render_check") as s:
            if s.todo:
                from .qc import render_check_available, render_comparison
                if not render_check_available() or base.train_dir is None:
                    run.log("render_check", "skipped", reason="gsplat/torch or trained base missing",
                            cmd=f"labsplat qc place {run_dir}")
                else:
                    for c, st in report["clips"].items():
                        if st["status"] in ("aligned", "roughly_aligned") or c == validate_against:
                            render_comparison(cfg, base, run_dir / "clips" / c / "sparse", clip_recs[c],
                                              run_dir / "render_check" / f"{c}.jpg")
    with run.step("finished"):
        pass
    return run_dir
