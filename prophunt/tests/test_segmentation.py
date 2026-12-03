from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from segment_room import dbscan_voxels, fit_plane, make_frame, write_subset
from inspect_ply import load_ply


def test_ransac_recovers_a_tilted_plane_despite_outliers():
    rng = np.random.default_rng(13)
    xy = rng.uniform(-1, 1, (500, 2))
    z = .2*xy[:, 0] - .3*xy[:, 1] + .7 + rng.normal(0, .0001, 500)
    points = np.vstack([np.column_stack([xy, z]), rng.uniform(-2, 2, (100, 3))])
    normal, offset, inliers = fit_plane(points, np.ones(len(points)), .002, rng, 200)
    expected = np.array([-.2, .3, 1.]); expected /= np.linalg.norm(expected)
    assert abs(normal @ expected) > .9999
    assert inliers[:500].sum() >= 495
    assert inliers[500:].sum() <= 3


def test_dbscan_keeps_two_groups_and_leaves_an_isolated_point_unassigned():
    rng = np.random.default_rng(4)
    points = np.vstack([rng.normal(0, .02, (50, 3)), rng.normal(1, .02, (50, 3)), [[10, 10, 10]]])
    labels = dbscan_voxels(points, .1, 5)
    assert len(set(labels[:50])) == 1 and len(set(labels[50:100])) == 1
    assert labels[0] != labels[50] and labels[-1] == -1


def test_frames_are_right_handed_and_invertible():
    rng = np.random.default_rng(5)
    points = rng.uniform(-1, 1, (100, 3))
    frame = make_frame(points, [0.1, -1, .05])
    basis = np.array(frame['basis'])
    assert np.allclose(basis @ basis.T, np.eye(3))
    assert np.linalg.det(basis) > .999
    game = (points-np.array(frame['origin'])) @ basis.T * frame['scale']
    assert np.allclose(game @ basis / frame['scale'] + frame['origin'], points)


def test_export_preserves_record_bytes_and_correct_vertex_count(tmp_path):
    dtype = np.dtype([(k, '<f4') for k in ['x', 'y', 'z', 'opacity', 'f_rest_0']])
    records = np.zeros(5, dtype=dtype)
    for i, k in enumerate(dtype.names): records[k] = np.arange(5) + i*.123
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex 5\n' +
              ''.join(f'property float {k}\n' for k in dtype.names) + 'end_header\n').encode()
    output = tmp_path / 'subset.ply'
    ids = np.array([4, 1, 3])
    write_subset(output, header, records, ids)
    _, recovered = load_ply(output)
    assert recovered.tobytes() == records[ids].tobytes()
