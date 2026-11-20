"""A small procedural helicopter, as triangle meshes.

The patrol intruder is drawn as a helicopter in two places that must agree:
the commander's markers (RViz / Foxglove, via the STL files that
``scripts/make_helicopter_mesh.py`` writes into ``meshes/``) and the Isaac Sim
viewport (``svg_multi_drone_single_domain.py`` builds USD meshes from the same
parts). Both come from this module, which is pure NumPy on purpose: the Isaac
launcher imports it by path, without ROS.

Frame: nose +X, left +Y, up +Z, metres, origin at the drone's position (the
PX4 body). The whole airframe fits the 1.1 m keep-out sphere of the default
``cbf_safety_radius_m`` (rotor diameter 1.1 m, length 1.1 m), so what is drawn
is what the CBF protects.

``parts()`` returns ``{name: (vertices (V, 3), faces (F, 3), rgb)}``; the
``rotor`` part is centred on the hub (``ROTOR_HUB`` in the body frame) so it
can be spun about its own Z axis.
"""

from __future__ import annotations

import struct

import numpy as np

# The airframe is drawn this much above the drone's origin, so the skids sit
# on the ground when the (iris) body rests 7 cm above it.
Z_OFFSET = 0.10
ROTOR_HUB = (0.0, 0.0, 0.215 + Z_OFFSET)

HULL = (0.82, 0.22, 0.16)
GLASS = (0.10, 0.16, 0.22)
DARK = (0.12, 0.12, 0.14)


def _ellipsoid(center, radii, rings: int = 10, sectors: int = 16):
    """Lat-long ellipsoid, poles on the X axis (so the nose is smooth)."""
    verts = [[radii[0], 0.0, 0.0]]
    for i in range(1, rings):
        phi = np.pi * i / rings
        for j in range(sectors):
            theta = 2.0 * np.pi * j / sectors
            verts.append([radii[0] * np.cos(phi),
                          radii[1] * np.sin(phi) * np.cos(theta),
                          radii[2] * np.sin(phi) * np.sin(theta)])
    verts.append([-radii[0], 0.0, 0.0])
    faces = []
    last = len(verts) - 1
    for j in range(sectors):
        k = (j + 1) % sectors
        faces.append([0, 1 + j, 1 + k])
        base = 1 + (rings - 2) * sectors
        faces.append([last, base + k, base + j])
    for i in range(rings - 2):
        a, b = 1 + i * sectors, 1 + (i + 1) * sectors
        for j in range(sectors):
            k = (j + 1) % sectors
            faces.append([a + j, b + j, b + k])
            faces.append([a + j, b + k, a + k])
    return np.array(verts) + np.asarray(center, dtype=float), np.array(faces)


def _frustum(p0, p1, r0: float, r1: float, sectors: int = 12):
    """Closed truncated cone from ``p0`` (radius r0) to ``p1`` (radius r1)."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    axis = p1 - p0
    axis /= np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    verts = []
    for p, r in ((p0, r0), (p1, r1)):
        for j in range(sectors):
            t = 2.0 * np.pi * j / sectors
            verts.append(p + r * (np.cos(t) * e1 + np.sin(t) * e2))
    verts.extend([p0, p1])
    c0, c1 = 2 * sectors, 2 * sectors + 1
    faces = []
    for j in range(sectors):
        k = (j + 1) % sectors
        faces.append([j, sectors + k, sectors + j])
        faces.append([j, k, sectors + k])
        faces.append([c0, k, j])
        faces.append([c1, sectors + j, sectors + k])
    return np.array(verts), np.array(faces)


def _box(center, size, yaw: float = 0.0):
    """Axis-aligned box of ``size``, rotated by ``yaw`` about Z, at ``center``."""
    h = 0.5 * np.asarray(size, dtype=float)
    verts = np.array([[sx * h[0], sy * h[1], sz * h[2]]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    c, s = np.cos(yaw), np.sin(yaw)
    verts = verts @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                      [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return verts + np.asarray(center, dtype=float), faces


def merge(meshes):
    """Concatenate ``[(vertices, faces), ...]`` into one mesh."""
    verts, faces, offset = [], [], 0
    for v, f in meshes:
        verts.append(np.asarray(v, dtype=float))
        faces.append(np.asarray(f, dtype=int) + offset)
        offset += len(v)
    return np.vstack(verts), np.vstack(faces)


def parts() -> dict:
    """The helicopter as coloured parts (see the module docstring)."""
    hull = merge([
        _ellipsoid((0.04, 0.0, 0.0), (0.32, 0.135, 0.15)),            # cabin
        _frustum((-0.16, 0.0, 0.045), (-0.74, 0.0, 0.075), 0.062, 0.022),  # tail boom
        _box((-0.71, 0.0, 0.15), (0.11, 0.014, 0.21)),                # fin
        _box((-0.58, 0.0, 0.065), (0.085, 0.24, 0.012)),              # stabiliser
        _frustum((0.0, 0.0, 0.12), (0.0, 0.0, 0.215), 0.03, 0.02),    # mast
    ])
    glass = _ellipsoid((0.185, 0.0, 0.028), (0.185, 0.118, 0.118))    # canopy
    gear = [
        _frustum((-0.22, side * 0.155, -0.215), (0.24, side * 0.155, -0.215),
                 0.012, 0.012, sectors=8)
        for side in (-1.0, 1.0)
    ]
    for side in (-1.0, 1.0):                                          # skid struts
        for x in (-0.12, 0.14):
            gear.append(_frustum((x, side * 0.09, -0.10), (x, side * 0.155, -0.215),
                                 0.009, 0.009, sectors=6))
    gear.append(_frustum((-0.74, 0.018, 0.16), (-0.74, 0.034, 0.16),   # tail rotor
                         0.095, 0.095, sectors=16))
    rotor = merge([
        _box((0.0, 0.0, 0.0), (1.10, 0.055, 0.008)),
        _box((0.0, 0.0, 0.0), (1.10, 0.055, 0.008), yaw=0.5 * np.pi),
        _frustum((0.0, 0.0, -0.012), (0.0, 0.0, 0.018), 0.04, 0.03),
    ])
    lift = np.array([0.0, 0.0, Z_OFFSET])
    gear = merge(gear)
    return {
        'hull': (hull[0] + lift, hull[1], HULL),
        'glass': (glass[0] + lift, glass[1], GLASS),
        'gear': (gear[0] + lift, gear[1], DARK),
        'rotor': (*rotor, DARK),          # about its hub: placed at ROTOR_HUB
    }


def body_mesh():
    """Everything but the main rotor, as one mesh (the marker body)."""
    p = parts()
    return merge([(p[k][0], p[k][1]) for k in ('hull', 'glass', 'gear')])


def rotor_mesh():
    """The main rotor about its hub (spin it about Z, place it at ROTOR_HUB)."""
    v, f, _ = parts()['rotor']
    return v, f


def write_binary_stl(path: str, vertices, faces, name: str = 'svg') -> int:
    """Write a binary STL (outward normals from the winding); returns the
    triangle count."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=int)
    tris = vertices[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-12)
    with open(path, 'wb') as out:
        out.write(name.encode('ascii')[:80].ljust(80, b' '))
        out.write(struct.pack('<I', len(tris)))
        for n, t in zip(normals, tris):
            out.write(struct.pack('<12fH', *n, *t.reshape(-1), 0))
    return len(tris)
