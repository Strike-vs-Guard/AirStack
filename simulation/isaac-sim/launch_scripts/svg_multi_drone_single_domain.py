#!/usr/bin/env python
"""
SVG ground control: multi-drone PX4 Pegasus launcher, single ROS domain.

Adapted from example_multi_px4_pegasus_launch_script.py with one key
difference: ALL drones share one ROS_DOMAIN_ID (default 0) and are isolated
by namespace (drone_1 ... drone_N) instead of by domain. This lets the
central svg_ground_control swarm commander (and its CBF safety filter) see
every drone's state from a single node.

PX4 SITL instance i keeps the standard per-instance MAVLink ports
(offboard 14540+i, onboard 14580+i, system id 1+i), matching
svg_ground_control/scripts/launch_sim_interfaces.sh.

Env:
 - NUM_ROBOTS (default 3): how many drones to spawn
 - SVG_DOMAIN_ID (default 0): the shared ROS domain
 - ENABLE_LIDAR (default false): attach an Ouster lidar to each drone
 - PLAY_SIM_ON_START (default true): autoplay timeline
 - DRONE_MODES (default all "sim"): comma-separated 'sim'|'real' per drone,
   length NUM_ROBOTS. 'sim' spawns a PX4 SITL body as usual; 'real' spawns a
   visual-only AVATAR (no SITL) that is teleported every step to that drone's
   /{name}/odometry_conversion/odometry — so a real (mocap/hardware) drone
   appears in the Isaac viewport at its live pose. Run with a GUI viewport
   (ISAAC_SIM_HEADLESS=false) and ROS_DOMAIN_ID matching the drones to see it.
 - SVG_SCENERY (default none): 'forest' adds a grass floor and trees around
   the flight volume -- visual only, no colliders. The layout is
   svg_ground_control/forest.py, the same one the forest_scenery node
   publishes as markers, so RViz / Foxglove and this viewport agree.
   SVG_FOREST_SEED (11), SVG_FOREST_CLEAR ("xlo,ylo,xhi,yhi", default the lab
   geofence footprint), SVG_FOREST_COUNT, SVG_FOREST_EXTENT tune it; keep them
   equal to the config's forest_scenery block.
   SVG_FOREST_BACKDROP (90; 0 = none) adds a sparser outer ring of trees,
   in this viewport only, so a camera above the canopy sees forest to the
   horizon instead of the edge of the shared layout.
 - SVG_SCENERY=airport: the ground is a REAL aerial photograph -- the one
   stored with an adsb_replay track (svg_ground_control/tracks/<name>.json,
   fetched by scripts/fetch_airport_imagery.py), laid out at the replay scale
   so the helicopter flies over the airport it actually circled. Visual only.
   SVG_AIRPORT_TRACK is the track (a name in tracks/ or a path),
   SVG_AIRPORT_SCALE the replay scale (50 = 1:50, the config's adsb_scale),
   SVG_AIRPORT_ORIGIN "x,y" where the track's reference point goes (0,0).
 - SVG_HELICOPTER_DRONES (default none): comma-separated drone names shown
   as a helicopter (e.g. drone_3, the patrol intruder). The body under it is
   unchanged -- same iris SITL dynamics for a 'sim' drone, same avatar
   tracking for a 'real' one; only the visible meshes are swapped
   (svg_ground_control/helicopter_mesh.py) and the main rotor spins.
   SVG_HELICOPTER_SCALE (1) draws it that many times larger, for wide shots.
 - SVG_KEEPOUT (default none): "drone_3=6.096x3.048" draws a cylinder of
   that radius x half-height (m) around the drone as a wire cage, and its
   footprint as a ring on the ground -- the well-clear volume of the
   adsb_replay demo (1000 ft x 500 ft at 1:50). It follows the drone's
   position but stays upright. Visual only.
 - SVG_DRONE_MARKERS (default none): "drone_1=2a78d6,drone_2=1baf7a" puts a
   glowing ball of SVG_MARKER_RADIUS (0.45 m) on those drones and a thin
   line from each down to the ground, so a 0.5 m drone and its HEIGHT can be
   seen in a shot that takes in a 90 m scene. Visual only.
 - SVG_REALTIME (default true): pace the loop so simulated time never runs
   ahead of the wall clock. Headless with no cameras this machine steps the
   sim ~2.5x faster than real time, and svg_ground_control's commander runs
   on the wall clock: every commanded velocity is then flown 2.5x too fast as
   the commander (and its CBF) sees it. Real time is also what a hybrid run
   with real drones needs. false = free-running, as before.
 - SVG_DRONE_COLOURS (default none): "drone_1=2a78d6,drone_2=1baf7a" paints
   those drones' airframes that colour, slightly glowing (visual only), so
   they can be seen and told apart from a distance -- the two values are the
   avoiders' colours in the plots and the video dashboard.
 - SVG_CAMERA (default "-9.5,-6.5,4.6,0.5,0,1.5,18" when scenery or a
   helicopter is requested: from the south-west, 12 m out and 4.6 m up, a
   shallow ~15 deg look across the flight volume, so a drone's HEIGHT reads
   against the ground and the tree line -- a steep top-down view hides it):
   viewport camera "ex,ey,ez,tx,ty,tz[,focal_mm]" (the optional seventh
   number is the lens: 18 = the default 60 deg, smaller = wider). For videos
   with the dashboard on the right use "-9.5,-6.5,4.6,1.7,-2.2,1.5,14", which
   puts the flight volume in the left two thirds.
 - SVG_VIEWPORT (default: the app's 1280x720): viewport render size "WxH",
   e.g. 1920x1080 for video frames.
 - SVG_SCREENSHOT_DIR (default none): save the viewport there every
   SVG_SCREENSHOT_PERIOD_S (10) wall seconds as isaac_NNN.png.
 - SVG_VIDEO_DIR (default none): a CONTROL directory for recording viewport
   frames on demand, driven by two files someone else writes there (the
   directory is normally under the bind-mounted repo, so the robot container
   can -- svg_ground_control/scripts/patrol_runs.py --video does):
     record   while it exists, frames are saved at SVG_VIDEO_FPS (15) into
              the sub-directory named by its one line of text, as
              frame_NNNNNN.<SVG_VIDEO_EXT> (jpg) plus frames.csv
              (index, wall time, sim time) for lining them up with a rosbag
     camera   one line in the SVG_CAMERA format; applied whenever it changes,
              so the view can be moved without restarting the sim
   Works headless: the viewport is rendered either way.
"""

import asyncio
import os
import sys
import time

import carb
from isaacsim import SimulationApp

# Must be created before any omni imports
_headless = os.environ.get("ISAAC_SIM_HEADLESS", "false").lower() == "true"
simulation_app = SimulationApp({"headless": _headless})

import omni.kit.app
import omni.timeline
import omni.usd

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from omni.isaac.core.world import World

# Pegasus imports
from pegasus.simulator.params import SIMULATION_ENVIRONMENTS
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.ogn.api.spawn_multirotor import spawn_px4_multirotor_node
# The lidar API is imported lazily where it is used, so a Pegasus version that
# names it differently only breaks ENABLE_LIDAR runs rather than every run.

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils")))
from scene_prep import scale_stage_prim, add_colliders, add_dome_light


# --------------------- CONFIGURATION ---------------------
ENV_URL = SIMULATION_ENVIRONMENTS["Default Environment"]
STAGE_SCALE = 1.0
DRONE_USD = "~/.local/share/ov/data/documents/Kit/shared/exts/pegasus.simulator/pegasus/simulator/assets/Robots/Iris/iris.usd"

NUM_ROBOTS = int(os.environ.get("NUM_ROBOTS", "3"))
SVG_DOMAIN_ID = int(os.environ.get("SVG_DOMAIN_ID", "0"))
ENABLE_LIDAR = os.environ.get("ENABLE_LIDAR", "false").lower() == "true"
ENABLE_CAMERA = os.environ.get("ENABLE_CAMERA", "false").lower() == "true"
# Which drones get a stereo camera. Each one is four render products, and they
# dominate the step time, so this defaults to the last drone (the intruder)
# rather than all of them.
CAMERA_DRONES = [n.strip() for n in os.environ.get("CAMERA_DRONES", "").split(",")
                 if n.strip()]


def _parse_drone_modes():
    """Per-drone 'sim'|'real' from DRONE_MODES (default all 'sim')."""
    raw = [m.strip() for m in os.environ.get("DRONE_MODES", "").split(",") if m.strip()]
    if not raw:
        return ["sim"] * NUM_ROBOTS
    if len(raw) != NUM_ROBOTS:
        raise ValueError(
            f"DRONE_MODES has {len(raw)} entries but NUM_ROBOTS={NUM_ROBOTS}")
    for m in raw:
        if m not in ("sim", "real"):
            raise ValueError(f"DRONE_MODES entries must be sim|real, got '{m}'")
    return raw


DRONE_MODES = _parse_drone_modes()

SCENERY = os.environ.get("SVG_SCENERY", "").strip().lower()
HELICOPTER_DRONES = [n.strip() for n in
                     os.environ.get("SVG_HELICOPTER_DRONES", "").split(",") if n.strip()]
HELICOPTER_SCALE = max(0.1, float(os.environ.get("SVG_HELICOPTER_SCALE", "1")))
AIRPORT_TRACK = os.environ.get("SVG_AIRPORT_TRACK", "").strip()
AIRPORT_SCALE = max(1e-3, float(os.environ.get("SVG_AIRPORT_SCALE", "50")))
AIRPORT_ORIGIN = [float(v) for v in
                  os.environ.get("SVG_AIRPORT_ORIGIN", "0,0").split(",") if v.strip()]
KEEPOUTS = [c.strip() for c in os.environ.get("SVG_KEEPOUT", "").split(",") if c.strip()]
DRONE_MARKERS = [c.strip() for c in os.environ.get("SVG_DRONE_MARKERS", "").split(",")
                 if c.strip()]
MARKER_RADIUS = max(0.05, float(os.environ.get("SVG_MARKER_RADIUS", "0.45")))
INTRUDER_COLOUR = (0.92, 0.41, 0.20)      # eb6834, the helicopter in the plots
DRONE_COLOURS = [c.strip() for c in os.environ.get("SVG_DRONE_COLOURS", "").split(",")
                 if c.strip()]
SCREENSHOT_DIR = os.environ.get("SVG_SCREENSHOT_DIR", "").strip()
SCREENSHOT_PERIOD_S = float(os.environ.get("SVG_SCREENSHOT_PERIOD_S", "10"))
ROTOR_REV_PER_S = 4.0
VIDEO_DIR = os.environ.get("SVG_VIDEO_DIR", "").strip()
VIDEO_FPS = max(1.0, float(os.environ.get("SVG_VIDEO_FPS", "15")))
VIDEO_EXT = os.environ.get("SVG_VIDEO_EXT", "jpg").strip().lstrip(".") or "jpg"
VIEWPORT_SIZE = os.environ.get("SVG_VIEWPORT", "").strip().lower()
REALTIME = os.environ.get("SVG_REALTIME", "true").lower() != "false"

# svg_ground_control's geometry modules (forest.py, helicopter_mesh.py) are
# pure NumPy and shared with the ROS side; import them from the source tree.
SVG_PACKAGE_DIR = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "robot", "ros_ws", "src", "svg_ground_control"))

# The PX4 SITL drones get their ROS domain via the OmniGraph ROS2Context
# (domain_id=SVG_DOMAIN_ID), but the in-process rclpy node that drives the
# real-drone avatars reads ROS_DOMAIN_ID from the environment. Align them so
# the avatar bridge subscribes to the drones' odometry on the right domain.
os.environ["ROS_DOMAIN_ID"] = str(SVG_DOMAIN_ID)
# ---------------------------------------------------------


# Enable required extensions
ext_manager = omni.kit.app.get_app().get_extension_manager()
for ext in [
    "omni.graph.core",
    "omni.graph.action",
    "omni.graph.action_nodes",
    "isaacsim.core.nodes",
    "omni.graph.ui",
    "omni.graph.visualization.nodes",
    "omni.graph.scriptnode",
    "omni.graph.window.action",
    "omni.graph.window.generic",
    "omni.graph.ui_nodes",
    "pegasus.simulator",
]:
    if not ext_manager.is_extension_enabled(ext):
        ext_manager.set_extension_enabled_immediate(ext, True)


def wait_for_stage(stage, timeout_s: float = 10.0):
    """Pump the Kit app loop until /World has content (scene fully loaded)."""
    for _ in range(int(timeout_s / 0.1)):
        omni.kit.app.get_app().update()
        world_prim = stage.GetPrimAtPath("/World")
        if world_prim.IsValid():
            non_physics = [c for c in world_prim.GetChildren() if c.GetName() != "PhysicsScene"]
            if non_physics:
                return True
        time.sleep(0.1)
    return False


def _svg_module(name: str):
    """Import svg_ground_control.<name> from the source tree (no ROS needed)."""
    import importlib
    if SVG_PACKAGE_DIR not in sys.path:
        sys.path.insert(0, SVG_PACKAGE_DIR)
    return importlib.import_module(f"svg_ground_control.{name}")


def _material(stage, path: str, rgb, roughness: float = 0.85, opacity: float = 1.0,
              glow: float = 0.0):
    """A plain UsdPreviewSurface of one colour; ``glow`` > 0 also makes it
    emit that fraction of the colour, so it stays readable in shade."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2])))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if opacity < 1.0:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if glow > 0.0:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(rgb[0] * glow), float(rgb[1] * glow), float(rgb[2] * glow)))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _mesh(stage, path: str, vertices, faces, material=None):
    """A triangle mesh prim (visual only: no collision API is applied)."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
                           for v in vertices])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def build_forest(stage):
    """Grass floor + trees from svg_ground_control/forest.py (visual only)."""
    forest = _svg_module("forest")
    import numpy as np

    clear = [float(v) for v in os.environ.get("SVG_FOREST_CLEAR", "").split(",") if v.strip()]
    clear_low = clear[:2] if len(clear) == 4 else list(forest.DEFAULT_CLEAR_LOW)
    clear_high = clear[2:] if len(clear) == 4 else list(forest.DEFAULT_CLEAR_HIGH)
    seed = int(os.environ.get("SVG_FOREST_SEED", str(forest.DEFAULT_SEED)))
    extent = float(os.environ.get("SVG_FOREST_EXTENT", str(forest.DEFAULT_EXTENT)))
    count = int(os.environ.get("SVG_FOREST_COUNT", str(forest.DEFAULT_COUNT)))
    trees = forest.forest_layout(seed=seed, clear_low=clear_low, clear_high=clear_high,
                                 extent=extent, count=count)
    # Backdrop: a camera above the canopy sees past the shared forest (its
    # half-size is `extent`) to bare ground and a hard horizon. A sparser
    # outer ring out to SVG_FOREST_BACKDROP metres -- drawn here only, the
    # markers do not need it -- carries the forest to the horizon.
    backdrop = float(os.environ.get("SVG_FOREST_BACKDROP", "90"))
    near = len(trees)
    if backdrop > extent:
        centre = 0.5 * (np.array(clear_low[:2]) + np.array(clear_high[:2]))
        trees = trees + forest.forest_layout(
            seed=seed + 1000, clear_low=centre - extent, clear_high=centre + extent,
            margin=0.0, extent=backdrop, min_spacing=2.4,
            count=int(0.6 * count * ((backdrop / extent) ** 2 - 1.0)))

    root = "/World/svg_scenery"
    UsdGeom.Xform.Define(stage, root)
    UsdGeom.Scope.Define(stage, root + "/Looks")
    # The floor sits a centimetre ABOVE the environment's grid so it hides
    # it (drones spawn at z = 0.07 and land on the collider underneath).
    corners = forest.ground_quad(clear_low, clear_high, extent=extent, z=0.01,
                                 pad=3000.0)
    _mesh(stage, root + "/ground", corners, [(0, 1, 2), (0, 2, 3)],
          _material(stage, root + "/Looks/grass", forest.GROUND, roughness=0.95))
    # One mesh per colour: a handful of prims however many trees there are.
    by_colour = {}
    for tree in trees:
        for verts, faces, rgb in forest.tree_meshes(tree):
            by_colour.setdefault(tuple(rgb), []).append((verts, faces))
    for k, (rgb, meshes) in enumerate(sorted(by_colour.items())):
        verts, faces, offset = [], [], 0
        for v, f in meshes:
            verts.append(v)
            faces.append(f + offset)
            offset += len(v)
        _mesh(stage, f"{root}/trees_{k}", np.vstack(verts), np.vstack(faces),
              _material(stage, f"{root}/Looks/tree_{k}", rgb))
    # A shallow camera sees the horizon: give the (otherwise flat grey) dome
    # a daylight-sky tint. It is the dome light add_dome_light() made.
    dome = stage.GetPrimAtPath("/World/DomeLight")
    if dome.IsValid():
        UsdLux.DomeLight(dome).CreateColorAttr(Gf.Vec3f(0.80, 0.90, 1.0))
        # ...and a stop more of it: seen from above, the canopy is
        # lit by the dome alone and came out too dark to see a drone against.
        UsdLux.DomeLight(dome).CreateExposureAttr(-2.1)
    print(f"[svg_multi_drone] forest: {near} trees (seed {seed}) around the "
          f"clearing {clear_low}..{clear_high} + {len(trees) - near} backdrop trees "
          f"out to {backdrop:g} m, visual only")


def build_airport(stage):
    """The aerial photograph of an adsb_replay track as the ground (visual only).

    Returns the photograph's footprint ``(west, south, east, north)`` in
    stage metres, or None when there is nothing to show.
    """
    import json
    path = AIRPORT_TRACK
    tracks_dir = os.path.join(SVG_PACKAGE_DIR, "tracks")
    for candidate in (path, os.path.join(tracks_dir, path),
                      os.path.join(tracks_dir, path + ".json")):
        if candidate and os.path.isfile(candidate):
            path = candidate
            break
    else:
        carb.log_warn(f"SVG_SCENERY=airport: SVG_AIRPORT_TRACK '{AIRPORT_TRACK}' not found")
        return None
    with open(path) as f:
        track = json.load(f)
    image = track.get("imagery")
    if not image:
        carb.log_warn(f"{path} has no imagery block (run fetch_airport_imagery.py)")
        return None
    picture = os.path.join(os.path.dirname(path), image["file"])
    ox, oy = (AIRPORT_ORIGIN + [0.0, 0.0])[:2]
    west, east = (image["west_m"] / AIRPORT_SCALE + ox, image["east_m"] / AIRPORT_SCALE + ox)
    south, north = (image["south_m"] / AIRPORT_SCALE + oy, image["north_m"] / AIRPORT_SCALE + oy)

    root = "/World/svg_scenery"
    UsdGeom.Xform.Define(stage, root)
    UsdGeom.Scope.Define(stage, root + "/Looks")
    # Plain ground to the horizon, just under the photograph; both sit above
    # the environment's grid (the collider the drones land on is underneath).
    far = 3000.0
    _mesh(stage, root + "/surround",
          [(-far, -far, 0.005), (far, -far, 0.005), (far, far, 0.005), (-far, far, 0.005)],
          [(0, 1, 2), (0, 2, 3)],
          _material(stage, root + "/Looks/surround", (0.33, 0.34, 0.29), roughness=0.95))
    photo = _mesh(stage, root + "/photo",
                  [(west, south, 0.012), (east, south, 0.012),
                   (east, north, 0.012), (west, north, 0.012)],
                  [(0, 1, 2), (0, 2, 3)])
    st = UsdGeom.PrimvarsAPI(photo.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])
    material = UsdShade.Material.Define(stage, root + "/Looks/photo")
    shader = UsdShade.Shader.Define(stage, root + "/Looks/photo/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    # No highlight: a photograph of the ground must not shine like a floor.
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    reader = UsdShade.Shader.Define(stage, root + "/Looks/photo/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, root + "/Looks/photo/texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(picture))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(photo.GetPrim()).Bind(material)
    dome = stage.GetPrimAtPath("/World/DomeLight")
    if dome.IsValid():
        UsdLux.DomeLight(dome).CreateColorAttr(Gf.Vec3f(0.80, 0.90, 1.0))
    print(f"[svg_multi_drone] airport: {track.get('title')} -- {picture} over "
          f"x {west:.1f}..{east:.1f}, y {south:.1f}..{north:.1f} m (1:{AIRPORT_SCALE:g}), "
          f"visual only")
    return west, south, east, north


class Followers:
    """Upright visual markers that follow a drone's POSITION (not its tilt):
    the well-clear cylinder, marker balls and the lines down to the ground."""

    def __init__(self, stage):
        self.stage = stage
        # (body prim path, translate op, line ops or None, stays on the ground)
        self.items = []
        self.root = "/World/svg_markers"
        UsdGeom.Xform.Define(stage, self.root)
        UsdGeom.Scope.Define(stage, self.root + "/Looks")
        self._reported = False

    def _line(self, name: str, material, radius: float = 0.035):
        line = UsdGeom.Cylinder.Define(self.stage, f"{self.root}/{name}_line")
        line.CreateRadiusAttr(radius)
        line.CreateHeightAttr(1.0)
        line.CreateAxisAttr("Z")
        xform = UsdGeom.Xformable(line.GetPrim())
        translate, scale = xform.AddTranslateOp(), xform.AddScaleOp()
        UsdShade.MaterialBindingAPI.Apply(line.GetPrim()).Bind(material)
        return translate, scale

    @staticmethod
    def _ring(radius: float, z: float, width: float, segments: int = 96):
        """A ring of square cross-section: (vertices, faces)."""
        import numpy as np
        angle = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
        corners = [(radius - width / 2, z - width / 2), (radius + width / 2, z - width / 2),
                   (radius + width / 2, z + width / 2), (radius - width / 2, z + width / 2)]
        verts = np.array([[r * np.cos(t), r * np.sin(t), h]
                          for t in angle for r, h in corners])
        faces = []
        for k in range(segments):
            n = (k + 1) % segments
            for c in range(4):
                d = (c + 1) % 4
                faces += [(4 * k + c, 4 * n + c, 4 * n + d), (4 * k + c, 4 * n + d, 4 * k + d)]
        return verts, np.array(faces)

    def add_keepout(self, body_path: str, name: str, radius: float, half_height: float):
        """A wire cage of the cylinder (a filled one hides what is inside it)
        plus its footprint on the ground."""
        import numpy as np
        solid = _material(self.stage, f"{self.root}/Looks/{name}_keepout",
                          INTRUDER_COLOUR, roughness=1.0, glow=0.55)
        holder = UsdGeom.Xform.Define(self.stage, f"{self.root}/{name}_keepout")
        translate = holder.AddTranslateOp()
        verts, faces, offset = [], [], 0
        for z in (half_height, 0.0, -half_height):
            v, f = self._ring(radius, z, 0.10 if z else 0.05)
            verts.append(v)
            faces.append(f + offset)
            offset += len(v)
        w = 0.03
        for t in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            x, y = radius * np.cos(t), radius * np.sin(t)
            box = np.array([[x + dx, y + dy, dz] for dz in (-half_height, half_height)
                            for dx, dy in ((-w, -w), (w, -w), (w, w), (-w, w))])
            quads = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
            verts.append(box)
            faces.append(np.array([tri for q in quads
                                   for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
                         + offset)
            offset += len(box)
        _mesh(self.stage, f"{self.root}/{name}_keepout/cage", np.vstack(verts),
              np.vstack(faces), solid)
        self.items.append((body_path, translate, self._line(name, solid, 0.05), False))
        # The footprint: the same circle flat on the ground under the drone.
        ground = UsdGeom.Xform.Define(self.stage, f"{self.root}/{name}_footprint")
        ground_translate = ground.AddTranslateOp()
        v, f = self._ring(radius, 0.0, 0.16)
        v[:, 2] = np.where(v[:, 2] > 0.0, 0.04, 0.03)
        _mesh(self.stage, f"{self.root}/{name}_footprint/ring", v, f, solid)
        self.items.append((body_path, ground_translate, None, True))
        print(f"[svg_multi_drone] {name}: keep-out cylinder {radius:g} m x "
              f"+/-{half_height:g} m (wire cage + ground ring)")

    def add_marker(self, body_path: str, name: str, rgb):
        material = _material(self.stage, f"{self.root}/Looks/{name}_marker", rgb,
                             roughness=1.0, glow=0.45)
        ball = UsdGeom.Sphere.Define(self.stage, f"{self.root}/{name}_marker")
        ball.CreateRadiusAttr(MARKER_RADIUS)
        translate = UsdGeom.Xformable(ball.GetPrim()).AddTranslateOp()
        UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(material)
        self.items.append((body_path, translate, self._line(name, material), False))
        print(f"[svg_multi_drone] {name}: marker ball {MARKER_RADIUS:g} m + ground line")

    def update(self):
        from isaacsim.core.utils.xforms import get_world_pose
        for body_path, translate, line, on_ground in self.items:
            try:
                position, _ = get_world_pose(body_path, fabric=True)
            except Exception:
                try:
                    position, _ = get_world_pose(body_path)
                except Exception:
                    continue
            x, y, z = (float(position[0]), float(position[1]), float(position[2]))
            translate.Set(Gf.Vec3d(x, y, 0.0 if on_ground else z))
            if line is not None:
                height = max(z, 0.02)
                line[0].Set(Gf.Vec3d(x, y, 0.5 * height))
                line[1].Set(Gf.Vec3f(1.0, 1.0, height))
        if self.items and not self._reported:
            self._reported = True
            print(f"[svg_multi_drone] markers following {len(self.items)} drone(s)")


def add_helicopter(stage, drone_prim_path: str, robot_name: str):
    """Swap a drone's visible meshes for the helicopter (visual only).

    Hides every mesh already under ``drone_prim_path`` (the iris body and
    props keep their physics) and parents the helicopter to the rigid body,
    so it moves with the vehicle. Returns the rotor's rotateZ op to spin.
    """
    heli = _svg_module("helicopter_mesh")
    drone_prim = stage.GetPrimAtPath(drone_prim_path)
    if not drone_prim.IsValid():
        carb.log_warn(f"{drone_prim_path} not found; no helicopter for {robot_name}")
        return None
    body = stage.GetPrimAtPath(drone_prim_path + "/body")
    parent = body if body.IsValid() else drone_prim
    for prim in Usd.PrimRange(drone_prim):
        if prim.IsA(UsdGeom.Mesh):
            UsdGeom.Imageable(prim).MakeInvisible()
    root = f"{parent.GetPath()}/helicopter"
    holder = UsdGeom.Xform.Define(stage, root)
    if abs(HELICOPTER_SCALE - 1.0) > 1e-6:
        holder.AddScaleOp().Set(Gf.Vec3f(HELICOPTER_SCALE, HELICOPTER_SCALE, HELICOPTER_SCALE))
    UsdGeom.Scope.Define(stage, root + "/Looks")
    rotor_op = None
    for name, (verts, faces, rgb) in heli.parts().items():
        material = _material(stage, f"{root}/Looks/{name}", rgb,
                             roughness=0.25 if name == "glass" else 0.55,
                             glow=0.15 if name == "hull" else 0.0)
        if name == "rotor":
            xform = UsdGeom.Xform.Define(stage, f"{root}/rotor")
            xform.AddTranslateOp().Set(Gf.Vec3d(*heli.ROTOR_HUB))
            rotor_op = xform.AddRotateZOp()
            rotor_op.Set(0.0)
            _mesh(stage, f"{root}/rotor/blades", verts, faces, material)
        else:
            _mesh(stage, f"{root}/{name}", verts, faces, material)
    print(f"[svg_multi_drone] {robot_name}: helicopter body on {parent.GetPath()}")
    return rotor_op


def tint_drone(stage, drone_prim_path: str, robot_name: str, hex_colour: str):
    """Paint a drone's whole airframe one bright colour (visual only).

    A black quadrotor a few pixels wide disappears against a forest canopy;
    in its plot colour it can be followed, and told from the other one. The
    material is bound on the drone's root, stronger than the meshes' own.
    """
    prim = stage.GetPrimAtPath(drone_prim_path)
    if not prim.IsValid():
        carb.log_warn(f"{drone_prim_path} not found; {robot_name} keeps its colours")
        return
    h = hex_colour.strip().lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    UsdGeom.Scope.Define(stage, f"{drone_prim_path}/SvgLooks")
    material = _material(stage, f"{drone_prim_path}/SvgLooks/tint", rgb, roughness=0.5,
                         glow=0.25)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        material, UsdShade.Tokens.strongerThanDescendants)
    print(f"[svg_multi_drone] {robot_name}: tinted #{h}")


def spawn_drone(index: int):
    """Spawn drone_<index> with vehicle_id=index on the shared ROS domain."""
    robot_name = f"drone_{index}"
    drone_prim = f"/World/drone{index}/base_link"
    # Spread drones along X, centered near origin
    init_x = 2.0 * (index - 1) - 2.0 * (NUM_ROBOTS - 1) / 2.0

    graph_handle = spawn_px4_multirotor_node(
        pegasus_node_name=f"PX4Multirotor_{index}",
        drone_prim=drone_prim,
        robot_name=robot_name,
        vehicle_id=index,
        domain_id=SVG_DOMAIN_ID,
        usd_file=DRONE_USD,
        init_pos=[init_x, 0.0, 0.07],
        init_orient=[0.0, 0.0, 0.0, 1.0],
    )

    wants_camera = (robot_name in CAMERA_DRONES if CAMERA_DRONES
                    else index == NUM_ROBOTS)
    if ENABLE_CAMERA and wants_camera:
        from pegasus.simulator.ogn.api.spawn_zed_camera import (
            add_zed_stereo_camera_subgraph)
        add_zed_stereo_camera_subgraph(
            parent_graph_handle=graph_handle,
            drone_prim=drone_prim,
            robot_name=robot_name,
            camera_name=f"ZEDCamera_{index}",
            camera_offset=[0.2, 0.0, -0.05],
            camera_rotation_offset=[0.0, 0.0, 0.0],
        )

    if ENABLE_LIDAR:
        from pegasus.simulator.ogn.api.spawn_ouster_lidar import (
            add_ouster_lidar_subgraph)
        add_ouster_lidar_subgraph(
            parent_graph_handle=graph_handle,
            drone_prim=drone_prim,
            robot_name=robot_name,
            lidar_name="OS1_REV6_128_10hz___512_resolution",
            lidar_topic_name="point_cloud_raw",
            lidar_offset=[0.0, 0.0, 0.025],
            lidar_rotation_offset=[0.0, 0.0, 0.0],
            lidar_min_range=0.75,
        )


def spawn_avatar(index: int, stage):
    """Spawn a visual-only avatar for a REAL drone (no PX4 SITL, no physics).

    References the same iris USD as the SITL bodies so it looks like a drone,
    but is just an Xform we teleport every step (see AvatarBridge) to the real
    drone's odometry. Returns (robot_name, translate_op, orient_op) so the
    bridge can update the transform in place. The per-step transform override
    dominates any embedded physics, so the avatar simply tracks the pose.
    """
    robot_name = f"drone_{index}"
    avatar_prim = f"/World/avatars/drone{index}"
    prim = stage.DefinePrim(avatar_prim, "Xform")
    prim.GetReferences().AddReference(os.path.expanduser(DRONE_USD))
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    translate_op = xform.AddTranslateOp()
    orient_op = xform.AddOrientOp()
    translate_op.Set(Gf.Vec3d(0.0, 0.0, 0.07))
    orient_op.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    xform.SetXformOpOrder([translate_op, orient_op])
    print(f"[svg_multi_drone] drone_{index} = REAL -> visual avatar, "
          f"tracking /{robot_name}/odometry_conversion/odometry")
    return robot_name, translate_op, orient_op


class AvatarBridge:
    """rclpy node that drives the real-drone avatars from their odometry.

    One subscription per real drone; ``update()`` (called each sim step) pumps
    rclpy once and writes the latest pose into each avatar's USD transform ops.
    Lives in the Isaac process — rclpy is available here (the Pegasus
    ros2_backend uses it too).
    """

    def __init__(self, avatars):
        # avatars: list of (robot_name, translate_op, orient_op)
        import rclpy
        from nav_msgs.msg import Odometry

        self._rclpy = rclpy
        try:
            rclpy.init()
        except Exception:  # already initialised elsewhere in the process
            pass
        self.node = rclpy.create_node("svg_avatar_bridge")
        self.ops = {name: (t, o) for name, t, o in avatars}
        self.latest = {}
        for name in self.ops:
            topic = f"/{name}/odometry_conversion/odometry"
            self.node.create_subscription(
                Odometry, topic, lambda msg, n=name: self._on_odom(n, msg), 10)

    def _on_odom(self, name, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.latest[name] = ((p.x, p.y, p.z), (q.w, q.x, q.y, q.z))

    def update(self):
        self._rclpy.spin_once(self.node, timeout_sec=0.0)
        for name, (translate_op, orient_op) in self.ops.items():
            pose = self.latest.get(name)
            if pose is None:
                continue
            (px, py, pz), (qw, qx, qy, qz) = pose
            translate_op.Set(Gf.Vec3d(px, py, pz))
            orient_op.Set(Gf.Quatf(qw, qx, qy, qz))

    def shutdown(self):
        try:
            self.node.destroy_node()
        except Exception:
            pass


class PegasusApp:

    def __init__(self):
        self.timeline = omni.timeline.get_timeline_interface()

        self.pg = PegasusInterface()
        self.pg._world = World(**self.pg._world_settings)
        self.world = self.pg.world

        # Keep the timeline stopped throughout setup so OmniGraph doesn't tick early.
        self.timeline.stop()

        self.pg.load_environment(ENV_URL)

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("Stage failed to load")

        if not wait_for_stage(stage):
            carb.log_warn("Stage load timed out — continuing anyway.")

        stage_prim = stage.GetPrimAtPath("/World/stage")
        if stage_prim.IsValid():
            scale_stage_prim(stage, "/World/stage", STAGE_SCALE)
            add_colliders(stage_prim)
            for _ in range(10):
                omni.kit.app.get_app().update()
        else:
            carb.log_warn("/World/stage not found — skipping scale and collision.")

        add_dome_light(stage)

        n_real = DRONE_MODES.count("real")
        print(f"[svg_multi_drone] Spawning {NUM_ROBOTS} drone(s) on ROS domain "
              f"{SVG_DOMAIN_ID}, modes={DRONE_MODES} "
              f"({NUM_ROBOTS - n_real} SITL + {n_real} avatar), "
              f"lidar={'on' if ENABLE_LIDAR else 'off'}")
        avatars = []
        for i in range(1, NUM_ROBOTS + 1):
            if DRONE_MODES[i - 1] == "real":
                avatars.append(spawn_avatar(i, stage))
            else:
                spawn_drone(i)

        # Scenery and the helicopter body (both visual only).
        footprint = None
        if SCENERY == "forest":
            build_forest(stage)
        elif SCENERY == "airport":
            footprint = build_airport(stage)
        elif SCENERY not in ("", "none"):
            carb.log_warn(f"SVG_SCENERY='{SCENERY}' unknown (use forest|airport); ignored")

        def body_path(name: str, what: str):
            try:
                index = int(name.rsplit("_", 1)[1])
                if not 1 <= index <= NUM_ROBOTS:
                    raise ValueError(name)
            except (IndexError, ValueError):
                carb.log_warn(f"{what}: no such drone '{name}'")
                return None
            if DRONE_MODES[index - 1] == "real":
                return f"/World/avatars/drone{index}"
            return f"/World/drone{index}/base_link/body"

        self.followers = None
        if KEEPOUTS or DRONE_MARKERS:
            self.followers = Followers(stage)
            for item in KEEPOUTS:
                name, _, size = item.partition("=")
                path = body_path(name.strip(), "SVG_KEEPOUT")
                try:
                    radius, half_height = (float(v) for v in size.lower().split("x"))
                except ValueError:
                    carb.log_warn(f"SVG_KEEPOUT: cannot use '{item}' (want drone_3=6.1x3.05)")
                    continue
                if path is not None:
                    self.followers.add_keepout(path, name.strip(), radius, half_height)
            for item in DRONE_MARKERS:
                name, _, colour = item.partition("=")
                path = body_path(name.strip(), "SVG_DRONE_MARKERS")
                h = colour.strip().lstrip("#")
                if path is None or len(h) != 6:
                    carb.log_warn(f"SVG_DRONE_MARKERS: cannot use '{item}'")
                    continue
                self.followers.add_marker(
                    path, name.strip(), [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
        self.rotor_ops = []
        for name in HELICOPTER_DRONES:
            try:
                index = int(name.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                carb.log_warn(f"SVG_HELICOPTER_DRONES: cannot parse '{name}'")
                continue
            if not 1 <= index <= NUM_ROBOTS:
                carb.log_warn(f"SVG_HELICOPTER_DRONES: no such drone '{name}'")
                continue
            path = (f"/World/avatars/drone{index}" if DRONE_MODES[index - 1] == "real"
                    else f"/World/drone{index}/base_link")
            op = add_helicopter(stage, path, name)
            if op is not None:
                self.rotor_ops.append(op)
        for item in DRONE_COLOURS:
            name, _, colour = item.partition("=")
            try:
                index = int(name.rsplit("_", 1)[1])
                if not 1 <= index <= NUM_ROBOTS or len(colour.strip().lstrip("#")) != 6:
                    raise ValueError(item)
            except (IndexError, ValueError):
                carb.log_warn(f"SVG_DRONE_COLOURS: cannot use '{item}' (want drone_1=2a78d6)")
                continue
            tint_drone(stage, (f"/World/avatars/drone{index}"
                               if DRONE_MODES[index - 1] == "real"
                               else f"/World/drone{index}/base_link"), name.strip(), colour)
        camera = os.environ.get("SVG_CAMERA", "").strip()
        if not camera and footprint is not None:
            # The whole photograph from the south, 35 degrees up.
            west, south, east, north = footprint
            cx, cy = 0.5 * (west + east), 0.5 * (south + north)
            span = max(east - west, north - south)
            camera = (f"{cx:.1f},{cy - 0.95 * span:.1f},{0.62 * span:.1f},"
                      f"{cx:.1f},{cy:.1f},0,18")
        if not camera and (SCENERY == "forest" or HELICOPTER_DRONES):
            camera = "-9.5,-6.5,4.6,0.5,0,1.5,18"
        if VIEWPORT_SIZE:
            try:
                from omni.kit.viewport.utility import get_active_viewport
                width, height = (int(v) for v in VIEWPORT_SIZE.split("x"))
                get_active_viewport().resolution = (width, height)
                print(f"[svg_multi_drone] viewport {width}x{height}")
            except Exception as exc:
                carb.log_warn(f"SVG_VIEWPORT ignored: {exc}")
        if camera:
            self._set_camera(camera, "SVG_CAMERA")
        # On-demand frame recording (SVG_VIDEO_DIR control files).
        self._video = {"poll": 0.0, "camera_mtime": None, "dir": None,
                       "csv": None, "count": 0, "next": 0.0}
        if VIDEO_DIR:
            os.makedirs(VIDEO_DIR, exist_ok=True)
            print(f"[svg_multi_drone] frame recording armed: {VIDEO_DIR}/record "
                  f"({VIDEO_FPS:g} fps, .{VIDEO_EXT}), camera file {VIDEO_DIR}/camera")
        self._pace = None          # (wall, sim) anchor of the real-time pacing
        self._shot_count = 0
        self._shot_time = time.time()
        if SCREENSHOT_DIR:
            os.makedirs(SCREENSHOT_DIR, exist_ok=True)

        # Bridge driving the real-drone avatars from their odometry. Created
        # only if there is at least one real drone, so pure-sim runs are
        # unchanged (and never import rclpy here).
        self.avatar_bridge = AvatarBridge(avatars) if avatars else None

        self.play_on_start = os.environ.get("PLAY_SIM_ON_START", "true").lower() == "true"

    def _set_camera(self, spec: str, source: str):
        """Viewport camera from "ex,ey,ez,tx,ty,tz[,focal_mm]"."""
        try:
            from isaacsim.core.utils.viewports import set_camera_view
            c = [float(v) for v in spec.replace(";", ",").split(",") if v.strip()]
            set_camera_view(eye=c[:3], target=c[3:6])
            if len(c) >= 7 and c[6] > 0.0:
                from omni.kit.viewport.utility import get_active_viewport
                stage = omni.usd.get_context().get_stage()
                prim = stage.GetPrimAtPath(str(get_active_viewport().camera_path))
                UsdGeom.Camera(prim).GetFocalLengthAttr().Set(c[6])
            print(f"[svg_multi_drone] camera <- {spec.strip()} ({source})")
        except Exception as exc:  # a view preference must never stop the sim
            carb.log_warn(f"{source} ignored: {exc}")

    def _video_tick(self):
        """Serve the SVG_VIDEO_DIR control files: move the camera, save frames."""
        v = self._video
        now = time.time()
        if now >= v["poll"]:
            v["poll"] = now + 0.2
            camera_file = os.path.join(VIDEO_DIR, "camera")
            try:
                mtime = os.path.getmtime(camera_file)
                if mtime != v["camera_mtime"]:
                    v["camera_mtime"] = mtime
                    with open(camera_file) as f:
                        self._set_camera(f.readline(), "camera file")
            except OSError:
                pass
            target = None
            try:
                with open(os.path.join(VIDEO_DIR, "record")) as f:
                    target = f.readline().strip() or "frames"
            except OSError:
                pass
            if target != v["dir"]:
                if v["csv"] is not None:
                    v["csv"].close()
                    print(f"[svg_multi_drone] recording stopped: {v['count']} frames "
                          f"in {os.path.join(VIDEO_DIR, v['dir'])}")
                v["dir"], v["csv"], v["count"] = target, None, 0
                if target is not None:
                    out = os.path.join(VIDEO_DIR, os.path.basename(target))
                    os.makedirs(out, exist_ok=True)
                    v["csv"] = open(os.path.join(out, "frames.csv"), "w")
                    v["csv"].write("index,wall_time,sim_time\n")
                    v["next"] = now
                    print(f"[svg_multi_drone] recording frames to {out}")
        if v["csv"] is None or now < v["next"]:
            return
        # Keep the cadence without bunching up after a slow frame.
        v["next"] = max(v["next"] + 1.0 / VIDEO_FPS, now + 0.5 / VIDEO_FPS)
        path = os.path.join(VIDEO_DIR, os.path.basename(v["dir"]),
                            f"frame_{v['count']:06d}.{VIDEO_EXT}")
        try:
            from omni.kit.viewport.utility import (capture_viewport_to_file,
                                                   get_active_viewport)
            capture_viewport_to_file(get_active_viewport(), path)
            v["csv"].write(f"{v['count']},{now:.4f},{float(self.world.current_time):.4f}\n")
            v["csv"].flush()
            v["count"] += 1
        except Exception as exc:
            carb.log_warn(f"frame capture failed: {exc}")

    def _screenshot(self):
        """Save the viewport (SVG_SCREENSHOT_DIR/isaac_NNN.png)."""
        path = os.path.join(SCREENSHOT_DIR, f"isaac_{self._shot_count:03d}.png")
        self._shot_count += 1
        try:
            from omni.kit.viewport.utility import (capture_viewport_to_file,
                                                   get_active_viewport)
            capture_viewport_to_file(get_active_viewport(), path)
        except Exception as exc:  # a picture must never stop the sim
            carb.log_warn(f"viewport screenshot failed: {exc}")

    def _hold_real_time(self):
        """Sleep off whatever lead simulated time has over the wall clock.

        A sim that cannot keep up is left alone: the anchor is moved rather
        than letting it sprint afterwards to catch up.
        """
        if not self.timeline.is_playing():
            self._pace = None
            return
        wall, sim = time.perf_counter(), float(self.world.current_time)
        if self._pace is None or sim < self._pace[1]:
            self._pace = (wall, sim)
            return
        lead = (sim - self._pace[1]) - (wall - self._pace[0])
        if lead > 0.0:
            time.sleep(min(lead, 0.25))
        elif lead < -0.5:
            self._pace = (wall, sim)

    def run(self):
        if self.play_on_start:
            self.timeline.play()
        else:
            self.timeline.stop()

        app = omni.kit.app.get_app()
        while simulation_app.is_running():
            world = World.instance()
            if world is not None and hasattr(world, '_scene'):
                world.step(render=True)
                if world is not self.world:
                    self.world = world
                    self.pg._world = world
            else:
                app.update()
            # Teleport real-drone avatars to their latest odometry every loop.
            if self.avatar_bridge is not None:
                self.avatar_bridge.update()
            if REALTIME:
                self._hold_real_time()
            if self.followers is not None:
                self.followers.update()
            if self.rotor_ops and self.timeline.is_playing():
                angle = (time.time() * ROTOR_REV_PER_S * 360.0) % 360.0
                for op in self.rotor_ops:
                    op.Set(angle)
            if VIDEO_DIR:
                self._video_tick()
            if SCREENSHOT_DIR and time.time() - self._shot_time >= SCREENSHOT_PERIOD_S:
                self._shot_time = time.time()
                self._screenshot()

        carb.log_warn("Closing simulation.")
        if self.avatar_bridge is not None:
            self.avatar_bridge.shutdown()
        self.timeline.stop()
        simulation_app.close()


def main():
    pg_app = PegasusApp()
    pg_app.run()


if __name__ == "__main__":
    main()
