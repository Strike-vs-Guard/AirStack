#!/usr/bin/env python3
"""Write the helicopter marker meshes into ``meshes/``.

    python3 scripts/make_helicopter_mesh.py            # from the package dir

Regenerates ``meshes/helicopter_body.stl`` and ``meshes/helicopter_rotor.stl``
from ``svg_ground_control/helicopter_mesh.py``. The STLs are checked in (the
commander's markers reference them as ``package://svg_ground_control/meshes/
...``); run this only after changing the geometry, then ``bws``.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from svg_ground_control import helicopter_mesh  # noqa: E402


def main() -> int:
    out_dir = os.path.join(os.path.dirname(HERE), 'meshes')
    os.makedirs(out_dir, exist_ok=True)
    for name, (verts, faces) in (('helicopter_body', helicopter_mesh.body_mesh()),
                                 ('helicopter_rotor', helicopter_mesh.rotor_mesh())):
        path = os.path.join(out_dir, name + '.stl')
        count = helicopter_mesh.write_binary_stl(path, verts, faces, name)
        low, high = verts.min(axis=0), verts.max(axis=0)
        print(f'{path}: {count} triangles, '
              f'x {low[0]:.2f}..{high[0]:.2f}  y {low[1]:.2f}..{high[1]:.2f}  '
              f'z {low[2]:.2f}..{high[2]:.2f} m')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
