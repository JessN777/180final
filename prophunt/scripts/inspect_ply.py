"""Inspect a Gaussian PLY without modifying the source or its coordinate frame."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

SCALARS = {
    'char': 'i1', 'uchar': 'u1', 'short': '<i2', 'ushort': '<u2',
    'int': '<i4', 'uint': '<u4', 'float': '<f4', 'double': '<f8',
    'int8': 'i1', 'uint8': 'u1', 'int16': '<i2', 'uint16': '<u2',
    'int32': '<i4', 'uint32': '<u4', 'float32': '<f4', 'float64': '<f8',
}


def load_ply(path: Path):
    lines, props, n, current = [], [], None, None
    with path.open('rb') as stream:
        for _ in range(1024):
            raw = stream.readline(4096)
            if not raw:
                raise ValueError('Missing end_header')
            lines.append(raw)
            words = raw.decode('ascii').strip().split()
            if words[:1] == ['element']:
                current = words[1]
                if current == 'vertex':
                    n = int(words[2])
                elif int(words[2]):
                    raise ValueError('This tool requires a vertex-only PLY')
            elif words[:1] == ['property'] and current == 'vertex':
                if len(words) != 3 or words[1] not in SCALARS:
                    raise ValueError('Unsupported vertex property')
                props.append((words[2], SCALARS[words[1]]))
            if words == ['end_header']:
                break
        else:
            raise ValueError('Header too long')
    header = b''.join(lines)
    if lines[0].strip() != b'ply' or b'format binary_little_endian 1.0' not in header:
        raise ValueError('Expected binary little-endian PLY')
    if n is None:
        raise ValueError('No vertex element')
    dtype = np.dtype(props)
    if path.stat().st_size != len(header) + n * dtype.itemsize:
        raise ValueError('Vertex count / body length mismatch')
    return header, np.memmap(path, mode='r', offset=len(header), dtype=dtype, shape=(n,))


def positions(vertices):
    return np.column_stack([vertices[k] for k in ('x', 'y', 'z')]).astype(np.float64)


def dc_colors(vertices):
    return np.clip(0.5 + 0.28209479177387814 * np.column_stack(
        [vertices[f'f_dc_{i}'] for i in range(3)]), 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    header, vertices = load_ply(args.input)
    xyz = positions(vertices)
    opacity = expit(vertices['opacity'].astype(np.float64))
    scales = np.exp(np.column_stack([vertices[f'scale_{i}'] for i in range(3)]).astype(np.float64))
    quats = np.column_stack([vertices[f'rot_{i}'] for i in range(4)])
    quantiles = [0, .005, .01, .05, .25, .5, .75, .95, .99, .995, 1]
    finite = np.all(np.isfinite(xyz), axis=1)
    report = {
        'input': args.input.name, 'bytes': args.input.stat().st_size,
        'md5': hashlib.md5(args.input.read_bytes()).hexdigest(),
        'sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'gaussians': len(vertices), 'properties': list(vertices.dtype.names),
        'format': 'binary_little_endian', 'bytes_per_gaussian': vertices.dtype.itemsize,
        'sh_degree': int(np.sqrt(1 + sum(k.startswith('f_rest_') for k in vertices.dtype.names) // 3)) - 1,
        'units': 'arbitrary; no real-world scale', 'up_axis_from_header': 'z',
        'quantiles': quantiles, 'xyz_quantiles': np.quantile(xyz[finite], quantiles, axis=0).tolist(),
        'opacity_quantiles': np.quantile(opacity, quantiles).tolist(),
        'linear_scale_quantiles': np.quantile(scales, quantiles, axis=0).tolist(),
        'quaternion_norm_quantiles': np.quantile(np.linalg.norm(quats, axis=1), quantiles).tolist(),
        'nonfinite_values_by_property': {k: int(np.count_nonzero(~np.isfinite(vertices[k]))) for k in vertices.dtype.names},
        'header': header.decode('ascii'),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'inspection.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(42)
    valid = np.flatnonzero(finite & (opacity > .05))
    chosen = rng.choice(valid, min(len(valid), 80000), replace=False)
    pts, rgb = xyz[chosen], dc_colors(vertices)[chosen]
    lo, hi = np.quantile(pts, [.025, .975], axis=0)
    margin = np.maximum(hi - lo, .001) * .04
    fig = plt.figure(figsize=(15, 11), facecolor='#f5f6fa', layout='constrained')
    for index, (a, b, title) in enumerate([(0, 1, 'Top: X–Y'), (0, 2, 'Side: X–Z'), (1, 2, 'Side: Y–Z')], 1):
        ax = fig.add_subplot(2, 2, index)
        ax.set_facecolor('#1d2635')
        ax.scatter(pts[:, a], pts[:, b], c=rgb, s=.4, alpha=.7, rasterized=True)
        ax.set(xlim=(lo[a]-margin[a], hi[a]+margin[a]), ylim=(lo[b]-margin[b], hi[b]+margin[b]),
               xlabel=f'{"XYZ"[a]} (arbitrary units)', ylabel=f'{"XYZ"[b]} (arbitrary units)', title=title)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.15)
    ax = fig.add_subplot(2, 2, 4, projection='3d')
    stride = max(1, len(pts) // 30000)
    ax.scatter(*pts[::stride].T, c=rgb[::stride], s=.3, alpha=.6, depthshade=False)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]),
           xlabel='X', ylabel='Y', zlabel='Z', title='3D Gaussian centers')
    ax.set_box_aspect(hi-lo)
    ax.view_init(elev=24, azim=38)
    fig.suptitle(f'Room splat inspection · {len(vertices):,} Gaussians', fontsize=20, fontweight='bold')
    fig.text(.5, .015, 'Gaussian centers coloured by SH DC · not a Gaussian render · zoom: 2.5–97.5% axis quantiles; source points unchanged',
             ha='center', fontsize=10)
    fig.set_constrained_layout_pads(h_pad=.5, w_pad=.3, hspace=.07, wspace=.06)
    fig.savefig(args.output / 'inspection_overview.png', dpi=160)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ['gaussians', 'sh_degree', 'xyz_quantiles', 'opacity_quantiles', 'linear_scale_quantiles']}, indent=2))


if __name__ == '__main__':
    main()
