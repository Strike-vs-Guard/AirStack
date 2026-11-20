"""Tests for the patrol demo's scenery: the forest layout and the helicopter mesh."""

from __future__ import annotations

import numpy as np

from svg_ground_control import forest, helicopter_mesh


def test_forest_is_seeded_and_keeps_the_clearing_free() -> None:
    a, b = forest.forest_layout(seed=11), forest.forest_layout(seed=11)
    assert a == b and len(a) == forest.DEFAULT_COUNT
    assert forest.forest_layout(seed=12) != a
    low = np.array(forest.DEFAULT_CLEAR_LOW) - forest.DEFAULT_MARGIN
    high = np.array(forest.DEFAULT_CLEAR_HIGH) + forest.DEFAULT_MARGIN
    for tree in a:
        xy = np.array([tree.x, tree.y])
        # the whole crown is outside the clearing (geofence footprint + margin)
        outside = np.maximum(np.maximum(low - xy, xy - high), 0.0)
        assert np.any(outside >= tree.radius - 1e-9)
    xy = np.array([[t.x, t.y] for t in a])
    gaps = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(a)) * 99
    assert gaps.min() >= 1.6 - 1e-9


def test_forest_mesh_is_consistent() -> None:
    trees = forest.forest_layout(seed=3, count=20)
    verts, faces, colours = forest.forest_mesh(trees)
    assert faces.shape[1] == 3 and len(colours) == len(faces)
    assert faces.min() == 0 and faces.max() == len(verts) - 1
    assert verts[:, 2].min() >= -1e-9 and verts[:, 2].max() <= 9.0
    quad = forest.ground_quad()
    assert quad.shape == (4, 3) and np.all(quad[:, 2] < 0.0)


def _outward_fraction(verts, faces) -> float:
    tri = verts[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return float(np.mean(np.einsum('ij,ij->i', normal, tri.mean(1) - verts.mean(0)) > 0))


def test_helicopter_mesh_faces_outward_and_fits_the_keep_out_sphere(tmp_path) -> None:
    for build in (lambda: helicopter_mesh._ellipsoid((0, 0, 0), (0.3, 0.1, 0.1)),
                  lambda: helicopter_mesh._frustum((0, 0, 0), (-1, 0, 0.1), 0.1, 0.05),
                  lambda: helicopter_mesh._box((0, 0, 0), (1.0, 0.2, 0.1))):
        assert _outward_fraction(*build()) == 1.0
    verts, faces = helicopter_mesh.body_mesh()
    rotor, rotor_faces = helicopter_mesh.rotor_mesh()
    # nose on +X, tail on -X, and nothing far outside the 2r = 1.1 m bubble
    assert verts[:, 0].max() > 0.3 and verts[:, 0].min() < -0.7
    assert np.linalg.norm(verts, axis=1).max() < 0.9
    assert abs(np.abs(rotor[:, :2]).max() - 0.55) < 1e-9
    path = tmp_path / 'body.stl'
    count = helicopter_mesh.write_binary_stl(str(path), verts, faces)
    assert count == len(faces) and path.stat().st_size == 84 + 50 * count
