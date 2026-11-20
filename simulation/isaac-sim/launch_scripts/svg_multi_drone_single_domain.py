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
 - SVG_HELICOPTER_DRONES (default none): comma-separated drone names shown
   as a helicopter (e.g. drone_3, the patrol intruder). The body under it is
   unchanged -- same iris SITL dynamics for a 'sim' drone, same avatar
   tracking for a 'real' one; only the visible meshes are swapped
   (svg_ground_control/helicopter_mesh.py) and the main rotor spins.
 - SVG_REALTIME (default true): pace the loop so simulated time never runs
   ahead of the wall clock. Headless with no cameras this machine steps the
   sim ~2.5x faster than real time, and svg_ground_control's commander runs
   on the wall clock: every commanded velocity is then flown 2.5x too fast as
   the commander (and its CBF) sees it. Real time is also what a hybrid run
   with real drones needs. false = free-running, as before.
 - SVG_CAMERA (default "9,-10,6.5,0.5,0,1.2" when scenery or a helicopter is
   requested): viewport camera "ex,ey,ez,tx,ty,tz".
 - SVG_SCREENSHOT_DIR (default none): save the viewport there every
   SVG_SCREENSHOT_PERIOD_S (10) wall seconds as isaac_NNN.png.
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

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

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
SCREENSHOT_DIR = os.environ.get("SVG_SCREENSHOT_DIR", "").strip()
SCREENSHOT_PERIOD_S = float(os.environ.get("SVG_SCREENSHOT_PERIOD_S", "10"))
ROTOR_REV_PER_S = 4.0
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


def _material(stage, path: str, rgb, roughness: float = 0.85, opacity: float = 1.0):
    """A plain UsdPreviewSurface of one colour."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2])))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if opacity < 1.0:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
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

    root = "/World/svg_scenery"
    UsdGeom.Xform.Define(stage, root)
    UsdGeom.Scope.Define(stage, root + "/Looks")
    # The floor sits a centimetre ABOVE the environment's grid so it hides
    # it (drones spawn at z = 0.07 and land on the collider underneath).
    corners = forest.ground_quad(clear_low, clear_high, extent=extent, z=0.01,
                                 pad=80.0)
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
    print(f"[svg_multi_drone] forest: {len(trees)} trees (seed {seed}) around the "
          f"clearing {clear_low}..{clear_high}, visual only")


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
    UsdGeom.Xform.Define(stage, root)
    UsdGeom.Scope.Define(stage, root + "/Looks")
    rotor_op = None
    for name, (verts, faces, rgb) in heli.parts().items():
        material = _material(stage, f"{root}/Looks/{name}", rgb,
                             roughness=0.25 if name == "glass" else 0.55)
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
        if SCENERY == "forest":
            build_forest(stage)
        elif SCENERY not in ("", "none"):
            carb.log_warn(f"SVG_SCENERY='{SCENERY}' unknown (use forest); ignored")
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
        camera = os.environ.get("SVG_CAMERA", "").strip()
        if not camera and (SCENERY == "forest" or HELICOPTER_DRONES):
            camera = "9,-10,6.5,0.5,0,1.2"
        if camera:
            try:
                from isaacsim.core.utils.viewports import set_camera_view
                c = [float(v) for v in camera.split(",")]
                set_camera_view(eye=c[:3], target=c[3:6])
            except Exception as exc:  # a view preference must never stop the sim
                carb.log_warn(f"SVG_CAMERA ignored: {exc}")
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
            if self.rotor_ops and self.timeline.is_playing():
                angle = (time.time() * ROTOR_REV_PER_S * 360.0) % 360.0
                for op in self.rotor_ops:
                    op.Set(angle)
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
