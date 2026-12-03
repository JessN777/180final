"""Conservative geometric grouping of a Gaussian splat; no semantic labels are inferred."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.special import expit

from inspect_ply import dc_colors, load_ply, positions


def write_subset(path, header, vertices, indices):
    """Copy complete records unchanged, replacing only the header's vertex count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_header = re.sub(rb'(?m)^element vertex \d+', f'element vertex {len(indices)}'.encode(), header)
    with path.open('wb') as stream:
        stream.write(new_header)
        vertices[indices].tofile(stream)


def voxelize(xyz, cell):
    keys = np.floor(xyz / cell).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    centers = np.column_stack([np.bincount(inverse, weights=xyz[:, i]) / counts for i in range(3)])
    return centers, inverse, counts


def fit_plane(points, weights, tolerance, rng, trials=350):
    if len(points) < 3:
        return None
    pick = rng.choice(len(points), min(len(points), 18000), replace=False)
    sample, w = points[pick], weights[pick]
    best_score, best = -1, None
    for _ in range(trials):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b-a, c-a)
        norm = np.linalg.norm(n)
        if norm < 1e-10:
            continue
        n /= norm
        d = -float(n @ a)
        inside = abs(sample @ n + d) <= tolerance
        score = float(w[inside].sum())
        if score > best_score:
            best_score, best = score, (n.copy(), d)
    if best is None:
        return None
    n, d = best
    for _ in range(3):
        inside = abs(points @ n + d) <= tolerance
        if inside.sum() < 3:
            break
        p = points[inside]
        center = np.average(p, axis=0, weights=weights[inside])
        _, _, vt = np.linalg.svd((p-center) * np.sqrt(weights[inside, None]), full_matrices=False)
        n = vt[-1]
        d = -float(n @ center)
    inside = abs(points @ n + d) <= tolerance
    if n[np.argmax(abs(n))] < 0:
        n, d = -n, -d
    return n, d, inside


def dbscan_voxels(points, eps, min_samples=5):
    """DBSCAN with connected core points and nearest-core border assignment."""
    labels = np.full(len(points), -1, dtype=np.int32)
    if not len(points):
        return labels
    tree = cKDTree(points)
    core = tree.query_ball_point(points, eps, return_length=True) >= min_samples
    core_ids = np.flatnonzero(core)
    if not len(core_ids):
        return labels
    ct = cKDTree(points[core])
    pairs = ct.query_pairs(eps, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), np.uint8), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(core_ids), len(core_ids))).tocsr()
    _, core_labels = connected_components(graph, directed=False)
    labels[core_ids] = core_labels
    border = np.flatnonzero(~core)
    if len(border):
        distance, nearest = ct.query(points[border], distance_upper_bound=eps)
        found = np.isfinite(distance)
        labels[border[found]] = core_labels[nearest[found]]
    return labels


def bounds(xyz):
    lo, hi = np.min(xyz, axis=0), np.max(xyz, axis=0)
    return {'min': lo.tolist(), 'max': hi.tolist(), 'center': ((lo+hi)/2).tolist(), 'size': (hi-lo).tolist()}


def make_frame(xyz, up, floor_point=None):
    up = np.asarray(up, dtype=float)
    up /= np.linalg.norm(up)
    right = np.array([1., 0, 0]) if abs(up[0]) < .9 else np.array([0., 0, 1.])
    right -= up * (right @ up)
    right /= np.linalg.norm(right)
    basis = np.stack([right, up, np.cross(right, up)])
    projected = xyz @ basis.T
    lo, hi = np.quantile(projected, [.02, .98], axis=0)
    floor = float(np.asarray(floor_point) @ up) if floor_point is not None else float(lo[1])
    origin = basis.T @ np.array([(lo[0]+hi[0])/2, floor, (lo[2]+hi[2])/2])
    scale = 7.0 / max(hi[0]-lo[0], hi[2]-lo[2])
    return {'basis': basis.tolist(), 'origin': origin.tolist(), 'scale': float(scale),
            'room': {'width': float((hi[0]-lo[0])*scale), 'depth': float((hi[2]-lo[2])*scale),
                     'height': float(max(3., (hi[1]-floor)*scale)),
                     'colliders': 'provisional rectangular room bounds'}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=Path('data/splat.ply'))
    ap.add_argument('--output', type=Path, default=Path('outputs/segmentation'))
    ap.add_argument('--assets', type=Path, default=Path('game/public/assets'))
    ap.add_argument('--seed', type=int, default=180)
    args = ap.parse_args()
    header, vertices = load_ply(args.input)
    xyz = positions(vertices)
    alpha = expit(vertices['opacity'].astype(np.float64))
    scales = np.exp(np.column_stack([vertices[f'scale_{i}'] for i in range(3)]).astype(np.float64))
    valid = np.all(np.isfinite(xyz), axis=1) & np.all(np.isfinite(scales), axis=1)
    reference = xyz[valid & (alpha >= .2)]
    center = np.median(reference, axis=0)
    qlo, qhi = np.quantile(reference, [.05, .95], axis=0)
    spread = np.maximum(qhi-qlo, 1e-6)
    extent = float(np.linalg.norm(spread))
    good = valid & (alpha >= .05) & (np.max(scales, axis=1) < .12*extent)
    good &= np.all(abs(xyz-center) < 2.5*spread, axis=1)
    kept = np.flatnonzero(good)
    if len(kept) < 1000:
        raise ValueError('Insufficient supported geometry for grouping')
    cell = extent * .003
    tolerance = extent * .0035
    vox, inverse, weights = voxelize(xyz[kept], cell)
    print(f'{len(vertices):,} source; {len(kept):,} supported; {len(vox):,} occupied voxels', flush=True)
    rng = np.random.default_rng(args.seed)
    voxel_labels = np.full(len(vox), -1, np.int32)
    planes = []
    remaining = np.arange(len(vox))
    for _ in range(8):
        fit = fit_plane(vox[remaining], weights[remaining], tolerance, rng)
        if fit is None:
            break
        normal, d, inside = fit
        chosen = remaining[inside]
        count = int(weights[chosen].sum())
        if count < max(2500, len(kept)*.025) or len(chosen) < 80:
            break
        number = len(planes)
        voxel_labels[chosen] = number
        planes.append({'normal': normal.tolist(), 'offset': d, 'support': count,
                       'centroid': np.average(vox[chosen], axis=0, weights=weights[chosen]).tolist()})
        remaining = remaining[~inside]
        print(f'Plane {number+1}: {count:,} Gaussians; normal {normal.round(3)}', flush=True)
    residual_ids = np.flatnonzero(voxel_labels < 0)
    residual_labels = dbscan_voxels(vox[residual_ids], cell*2.8, min_samples=5)
    unique = np.unique(residual_labels[residual_labels >= 0])
    for number in unique:
        ids = residual_ids[residual_labels == number]
        if weights[ids].sum() >= 150:
            voxel_labels[ids] = len(planes)+int(number)
    assignments = np.full(len(vertices), -1, np.int32)
    assignments[kept] = voxel_labels[inverse]
    args.output.mkdir(parents=True, exist_ok=True)
    args.assets.mkdir(parents=True, exist_ok=True)
    np.save(args.output / 'source_labels.npy', assignments)
    segments = []
    candidate_labels = []
    for label in sorted(np.unique(assignments[assignments >= 0])):
        ids = np.flatnonzero(assignments == label)
        plane = label < len(planes)
        identifier = f'plane_{label+1:02d}' if plane else f'region_{label-len(planes)+1:03d}'
        box = bounds(xyz[ids])
        entry = {'id': identifier, 'label_id': int(label), 'count': len(ids),
                 'role': 'plane_candidate' if plane else 'prop_candidate', 'class_label': None,
                 'reviewed': False, 'bounds': box, 'file': f'{identifier}.ply',
                 'indices': f'{identifier}.indices.npy'}
        if plane:
            entry['plane'] = planes[label]
        else:
            size = np.array(box['size'])
            if len(ids) >= 300 and max(size) < extent*.6 and min(size) > cell:
                candidate_labels.append((len(ids), int(label), entry))
        write_subset(args.output / entry['file'], header, vertices, ids)
        np.save(args.output / entry['indices'], ids.astype(np.uint32))
        segments.append(entry)
    uncertain = np.flatnonzero(assignments < 0)
    write_subset(args.output / 'uncertain.ply', header, vertices, uncertain)
    np.save(args.output / 'uncertain.indices.npy', uncertain.astype(np.uint32))
    # The game preview suppresses unsupported wisps and unusually broad Gaussians.
    # Full, lossless partition exports above still retain every source Gaussian.
    render_mask = good & (assignments >= 0) & (alpha >= .15) & (np.max(scales, axis=1) < extent*.015)
    clean = np.flatnonzero(render_mask)
    write_subset(args.assets / 'scene.ply', header, vertices, clean)
    clean.astype('<u4').tofile(args.assets / 'scene.indices.bin')
    # The largest plane is only an orientation suggestion. Keep axis alternatives for review.
    floor_point = None
    up = np.array([0., 0, 1.])
    if planes:
        p = planes[0]
        normal = np.asarray(p['normal'])
        sign = 1 if np.median(xyz[clean] @ normal + p['offset']) >= 0 else -1
        up = normal * sign
        floor_point = np.asarray(p['centroid'])
    frames = {'auto': make_frame(xyz[clean], up, floor_point)}
    for name, axis in [('z', [0, 0, 1]), ('y', [0, 1, 0]), ('minus-y', [0, -1, 0]), ('minus-z', [0, 0, -1])]:
        frames[name] = make_frame(xyz[clean], axis)
    frame = frames['auto']
    scale, origin, basis = frame['scale'], np.asarray(frame['origin']), np.asarray(frame['basis'])
    def game_position(p):
        return (basis @ (np.asarray(p)-origin)*scale).tolist()
    props = []
    for _, label, entry in sorted(candidate_labels, reverse=True)[:8]:
        ids = np.flatnonzero((assignments == label) & render_mask)
        if len(ids) < 10:
            continue
        asset = f'{entry["id"]}.ply'
        write_subset(args.assets / asset, header, vertices, ids)
        size = abs(basis) @ np.asarray(entry['bounds']['size'])*scale
        props.append({**entry, 'render_count': len(ids), 'url': f'assets/{asset}', 'source_center': entry['bounds']['center'],
                      'game_center': game_position(entry['bounds']['center']),
                      'game_size': size.tolist()})
    if not props:
        print('No compact residual candidates: use the browser box-extraction tool.', flush=True)
    report = {'method': 'RANSAC planes + voxel DBSCAN; geometry only', 'seed': args.seed,
              'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
              'total_gaussians': len(vertices), 'quality_supported': len(kept),
              'uncertain_count': len(uncertain), 'plane_count': len(planes),
              'region_count': len(segments)-len(planes), 'segments': segments,
              'parameters': {'voxel_cell': cell, 'plane_tolerance': tolerance, 'dbscan_eps': cell*2.8,
                             'opacity_min': .05, 'scale_max': extent*.12, 'units': 'arbitrary splat units'},
              'notes': ['No semantic classifier or SAM/GARField model was run.',
                        'Plane roles and prop identities require review.',
                        'Uncertain includes quality outliers and unclustered geometry; nothing is deleted.',
                        'Every original Gaussian belongs to exactly one exported segment or uncertain.ply.',
                        'The game preview uses a stricter render-only quality mask; partition exports are unchanged.'],
              'preview_filter': {'rendered_gaussians': len(clean), 'min_opacity': .15,
                                 'max_axis_scale': extent*.015, 'require_geometric_group': True}}
    (args.output / 'segments.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (args.output / 'segment_counts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'gaussians', 'role', 'file'])
        writer.writeheader()
        for entry in segments:
            writer.writerow({'id': entry['id'], 'gaussians': entry['count'], 'role': entry['role'], 'file': entry['file']})
        writer.writerow({'id': 'uncertain', 'gaussians': len(uncertain), 'role': 'uncertain', 'file': 'uncertain.ply'})
    manifest = {'title': 'Captured room', 'units': 'game units; not metres',
                'source_gaussians': len(vertices), 'rendered_gaussians': len(clean),
                'source_sha256': report['input_sha256'], 'scene_url': 'assets/scene.ply',
                'source_origin': origin.tolist(), 'source_to_game_scale': scale,
                'frames': frames, 'default_frame': 'auto',
                'orientation_note': 'Auto uses the dominant plane as a suggested floor; review orientation and colliders in the demo.',
                'props': props, 'room': frame['room'],
                'segmentation_report': '../../../outputs/segmentation/segments.json'}
    (args.assets / 'scene.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    # Verify disjoint, complete partition and exact records in every exported subset.
    total = len(uncertain)
    for entry in segments:
        ids = np.load(args.output / entry['indices'])
        _, recovered = load_ply(args.output / entry['file'])
        assert np.array_equal(recovered, vertices[ids])
        total += len(ids)
    assert total == len(vertices)
    print(json.dumps({'planes': len(planes), 'regions': report['region_count'],
                      'uncertain': len(uncertain), 'demo_candidates': len(props),
                      'room': manifest['room'], 'partition_verified': True}, indent=2), flush=True)
    make_overview(args.output, xyz, assignments, segments)


def make_overview(output, xyz, assignments, segments):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rng = np.random.default_rng(180)
    accepted = np.flatnonzero(assignments >= 0)
    ids = rng.choice(accepted, min(80000, len(accepted)), replace=False)
    lo, hi = np.quantile(xyz[ids], [.01, .99], axis=0)
    cmap = plt.get_cmap('turbo')
    palette = {s['label_id']: cmap(i / max(1, len(segments)-1)) for i, s in enumerate(segments)}
    colors = np.array([palette[int(x)] for x in assignments[ids]])
    fig, axes = plt.subplots(1, 3, figsize=(18, 9), layout='constrained')
    for ax, (a, b) in zip(axes, [(0, 1), (0, 2), (1, 2)]):
        ax.set_facecolor('#162332')
        ax.scatter(xyz[ids, a], xyz[ids, b], c=colors, s=.6, alpha=.65, rasterized=True)
        ax.set(xlim=(lo[a], hi[a]), ylim=(lo[b], hi[b]), xlabel=f'{"XYZ"[a]} (arbitrary units)',
               ylabel=f'{"XYZ"[b]} (arbitrary units)')
        ax.set_aspect('equal', adjustable='box')
    handles = [Line2D([], [], marker='o', linestyle='', color=palette[s['label_id']],
                      label=f'{s["id"]} · {s["count"]:,}') for s in segments]
    fig.legend(handles=handles, loc='outside lower center', ncol=6, fontsize=9)
    fig.suptitle('Geometric grouping · candidate regions, not recognized objects', fontsize=18, fontweight='bold')
    fig.savefig(output / 'labelled_overview.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
