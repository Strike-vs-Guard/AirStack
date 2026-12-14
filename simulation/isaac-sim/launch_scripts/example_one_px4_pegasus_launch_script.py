#!/usr/bin/env python
"""
Example single-drone PX4 launcher with scene preparation.

Demonstrates:
 - Loading a Pegasus world with an environment (ISAAC_SIM_SCENE, ISAAC_SIM_STAGE_SCALE)
 - Spawning at ISAAC_SIM_SPAWN_XY, heading ISAAC_SIM_SPAWN_YAW
 - Scaling the environment prim and adding collision geometry
 - Adding a dome light
- Spawning a PX4 multirotor with ZED camera and RTX lidar
 - Optionally saving the prepared scene as a self-contained USD
"""

import math
import os
import sys
import time
import asyncio

import carb
from isaacsim import SimulationApp

_LIVESTREAM = os.environ.get("ISAAC_SIM_LIVESTREAM", "").lower() == "true"

# Must be created before any omni imports.
#
# When livestreaming, mirror the NVIDIA reference config from
# simulation/isaac-sim/standalone_examples/api/isaacsim.simulation_app/livestream.py
# so the Kit GUI (menu bar, toolbar, viewport, status bar) actually gets
# rendered into the WebRTC stream instead of just the bare 3D viewport.
# Key field: `hide_ui: False` — SimulationApp's default when `headless=True`
# is to also hide the UI; the livestream reference opts back into showing
# it. `display_options=3286` is the same bitmask the reference uses to keep
# the default grid + axes visible at scene start.
if _LIVESTREAM:
    _SIM_APP_CONFIG = {
        "width": 1280,
        "height": 720,
        "window_width": 1920,
        "window_height": 1080,
        "headless": True,
        "hide_ui": False,
        "renderer": "RaytracedLighting",
        "display_options": 3286,
    }
else:
    _SIM_APP_CONFIG = {"headless": False}

simulation_app = SimulationApp(launch_config=_SIM_APP_CONFIG)

if _LIVESTREAM:
    # Headless + WebRTC livestream when ISAAC_SIM_LIVESTREAM=true (set by the
    # OSMO airstack-osmo-workspace entrypoint and the isaac-sim-livestream
    # Compose profile). Local desktop dev keeps the original windowed behavior.
    # Mirrors AirStack's standalone livestream reference at
    # simulation/isaac-sim/standalone_examples/api/isaacsim.simulation_app/livestream.py
    from isaacsim.core.utils.extensions import enable_extension
    simulation_app.set_setting("/app/window/drawMouse", True)
    simulation_app.set_setting("/app/livestream/enabled", True)

    # Pin the UDP media port so it stays inside the narrow set of ports we
    # publish from this container and that `airstack osmo:webrtc` forwards.
    #
    # Kit 107's WebRTC livestream picks a UDP media port dynamically. The
    # documented `omni.services.livestream.nvcf` defaults were
    # minHostPort=47998 / maxHostPort=48020 / fixedHostPort=0, but the
    # actual Kit binary ignored that range on airstack-dev-13 and bound to
    # UDP 49042 — outside both the Compose-published port range AND the
    # default osmo `--udp` forward (47995-48012,49000-49007). Result:
    # signaling worked (TCP 49100), the WebRTC Streaming Client window
    # opened, but every media packet was dropped → black viewport +
    # the `NVST_CCE_DISCONNECTED when m_connectionCount 0 != 1` underflow
    # storm in the Kit log.
    #
    # Set all three settings so whichever code path the plugin reads, it
    # lands on UDP 49099. The value of 49099 is picked as one-off from the
    # 49100 signaling port — same range, easy to remember, and TCP/UDP can
    # coexist on the same number if anyone later wants a single port.
    LIVESTREAM_UDP_PORT = int(os.environ.get("ISAAC_SIM_LIVESTREAM_UDP_PORT", "49099"))
    simulation_app.set_setting("/app/livestream/fixedHostPort", LIVESTREAM_UDP_PORT)
    simulation_app.set_setting("/app/livestream/minHostPort", LIVESTREAM_UDP_PORT)
    simulation_app.set_setting("/app/livestream/maxHostPort", LIVESTREAM_UDP_PORT)

    enable_extension("omni.kit.livestream.webrtc")

import omni.kit.app
import omni.timeline
import omni.usd

from omni.isaac.core.world import World

# Pegasus imports
from pegasus.simulator.params import SIMULATION_ENVIRONMENTS
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.ogn.api.spawn_multirotor import spawn_px4_multirotor_node
from pegasus.simulator.ogn.api.spawn_zed_camera import add_zed_stereo_camera_subgraph
from pegasus.simulator.ogn.api.spawn_rtx_lidar import add_rtx_lidar_subgraph

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils")))
from scene_prep import scale_stage_prim, add_colliders, add_dome_light, save_scene_as_contained_usd


def resolve_scene_from_env(default_key="Default Environment"):
    """ISAAC_SIM_SCENE (a SIMULATION_ENVIRONMENTS key or a USD URL/path) and
    ISAAC_SIM_STAGE_SCALE, as upstream's pegasus_app.resolve_scene_from_env.
    Unset scene -> ``default_key``; unset scale -> 1.0."""
    scene = os.environ.get("ISAAC_SIM_SCENE", "").strip()
    scale = float(os.environ.get("ISAAC_SIM_STAGE_SCALE") or 1.0)
    if not scene:
        return SIMULATION_ENVIRONMENTS[default_key], scale
    if scene in SIMULATION_ENVIRONMENTS:
        return SIMULATION_ENVIRONMENTS[scene], scale
    if "://" in scene or scene.endswith((".usd", ".usda", ".usdc", ".usdz")):
        return scene, scale
    raise ValueError(f"ISAAC_SIM_SCENE '{scene}' is neither a SIMULATION_ENVIRONMENTS key nor a USD reference")


def resolve_spawn_xy_from_env(default=(0.0, 0.0)):
    """ISAAC_SIM_SPAWN_XY ("x,y" in meters), as upstream's
    pegasus_app.resolve_spawn_center_from_env. Unset -> ``default``."""
    raw = os.environ.get("ISAAC_SIM_SPAWN_XY", "").strip()
    if not raw:
        return default
    try:
        x, y = (float(v) for v in raw.split(","))
        return (x, y)
    except ValueError:
        carb.log_warn(f"ISAAC_SIM_SPAWN_XY='{raw}' is not 'x,y' — using {default}.")
        return default


def resolve_spawn_yaw_from_env(default=0.0):
    """ISAAC_SIM_SPAWN_YAW (degrees about z, counter-clockwise from +x).
    Unset -> ``default``."""
    raw = os.environ.get("ISAAC_SIM_SPAWN_YAW", "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        carb.log_warn(f"ISAAC_SIM_SPAWN_YAW='{raw}' is not a number — using {default}.")
        return default


def resolve_lidar_from_env(default_config="ouster_os1", default_min_range=0.75):
    """ISAAC_SIM_LIDAR_CONFIG (an alias of add_rtx_lidar_subgraph, e.g. ouster_os0) and
    ISAAC_SIM_LIDAR_MIN_RANGE (m). Unset -> the defaults; "none" -> no lidar."""
    config = os.environ.get("ISAAC_SIM_LIDAR_CONFIG", "").strip() or default_config
    raw = os.environ.get("ISAAC_SIM_LIDAR_MIN_RANGE", "").strip()
    try:
        min_range = float(raw) if raw else default_min_range
    except ValueError:
        carb.log_warn(f"ISAAC_SIM_LIDAR_MIN_RANGE='{raw}' is not a number — using {default_min_range}.")
        min_range = default_min_range
    return config, min_range


# --------------------- CONFIGURATION ---------------------
# Environment to load and the scale applied to /World/stage (0.01 converts
# cm→m for Nucleus assets; 1.0 if already in meters), from ISAAC_SIM_SCENE /
# ISAAC_SIM_STAGE_SCALE; unset -> the Pegasus default environment at scale 1.
ENV_URL, STAGE_SCALE = resolve_scene_from_env()

# Drone spawn point on the floor (meters), from ISAAC_SIM_SPAWN_XY; unset -> origin.
SPAWN_X, SPAWN_Y = resolve_spawn_xy_from_env()

# Drone heading at spawn (degrees), from ISAAC_SIM_SPAWN_YAW; unset -> 0 (facing +x).
# init_orient is (x, y, z, w): a rotation of SPAWN_YAW about z.
SPAWN_YAW = resolve_spawn_yaw_from_env()
SPAWN_ORIENT = [0.0, 0.0, math.sin(math.radians(SPAWN_YAW) / 2), math.cos(math.radians(SPAWN_YAW) / 2)]

# Light inside a closed scene, from ISAAC_SIM_ROOM_LIGHT ("x,y,z" in meters);
# unset -> none. Walls + ceiling block the dome light completely, so cameras
# inside a closed room render black without it (turning off the dome light's
# shadows does not help: measured all-zero RGB).
def resolve_room_light_from_env():
    raw = os.environ.get("ISAAC_SIM_ROOM_LIGHT", "").strip()
    if not raw:
        return None
    try:
        x, y, z = (float(v) for v in raw.split(","))
    except ValueError:
        carb.log_warn(f"ISAAC_SIM_ROOM_LIGHT='{raw}' is not 'x,y,z' — no room light.")
        return None
    return x, y, z


ROOM_LIGHT_XYZ = resolve_room_light_from_env()
ROOM_LIGHT_RADIUS = 0.5  # m; only the size of the bright ball the cameras see

# Set to a directory path to export a self-contained USD after scene prep.
# Set to None to skip saving.
SAVE_SCENE_TO = None  # e.g. os.path.expanduser("~/AirStack/my_scene/")

DRONE_USD = "~/.local/share/ov/data/documents/Kit/shared/exts/pegasus.simulator/pegasus/simulator/assets/Robots/Iris/iris.usd"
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


class PegasusApp:

    def __init__(self):
        self.timeline = omni.timeline.get_timeline_interface()

        # Start Pegasus interface + world
        self.pg = PegasusInterface()
        self.pg._world = World(**self.pg._world_settings)
        self.world = self.pg.world

        # Keep the timeline stopped throughout setup so that OmniGraph's
        # OnPlaybackTick never fires.
        self.timeline.stop()

        # Load environment
        print(f"[example_one] Scene: {ENV_URL} (stage_scale={STAGE_SCALE}) spawn=({SPAWN_X}, {SPAWN_Y}) yaw={SPAWN_YAW} deg")
        self.pg.load_environment(ENV_URL)

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("Stage failed to load")

        # Wait for the environment to finish loading before modifying it
        if not wait_for_stage(stage):
            carb.log_warn("Stage load timed out — continuing anyway.")

        # ----- Scene preparation -----

        # Scale /World/stage if the asset uses non-metric units (e.g. cm).
        # Remove or set STAGE_SCALE=1.0 if the environment is already in meters.
        stage_prim = stage.GetPrimAtPath("/World/stage")
        if stage_prim.IsValid():
            scale_stage_prim(stage, "/World/stage", STAGE_SCALE)

            # Apply CollisionAPI to every mesh so physics works correctly
            add_colliders(stage_prim)

            # Let the app process the transform and collision changes
            for _ in range(10):
                omni.kit.app.get_app().update()
        else:
            carb.log_warn("/World/stage not found — skipping scale and collision.")

        # Add a dome light for uniform scene illumination.
        # Pass intensity/exposure kwargs to override defaults defined in scene_prep.
        add_dome_light(stage)
        if ROOM_LIGHT_XYZ is not None:
            # Sphere light whose illuminance on the floor straight below it
            # equals the dome's on an open floor. Dome: radiance
            # L = I_dome * 2^exposure, floor illuminance E = pi * L. Sphere of
            # radius r and radiance L_s at distance d = z: E = L_s * pi r^2 / d^2.
            # Equal  =>  L_s = L * d^2 / r^2.
            from pxr import Gf, UsdGeom, UsdLux
            dome = UsdLux.DomeLight.Get(stage, "/World/DomeLight")
            dome_radiance = dome.GetIntensityAttr().Get() * 2.0 ** dome.GetExposureAttr().Get()
            x, y, z = ROOM_LIGHT_XYZ
            intensity = dome_radiance * z**2 / ROOM_LIGHT_RADIUS**2
            light = UsdLux.SphereLight.Define(stage, "/World/RoomLight")
            light.CreateRadiusAttr(ROOM_LIGHT_RADIUS)
            light.CreateIntensityAttr(intensity)
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, y, z))
            print(f"[example_one] Room light at ({x}, {y}, {z}), radius {ROOM_LIGHT_RADIUS} m, intensity {intensity:.0f}")

        # Optionally save the prepared scene as a self-contained USD package.
        # The Collector copies all Nucleus-hosted textures and MDLs locally.
        if SAVE_SCENE_TO:
            import tempfile
            tmp_usd = os.path.join(tempfile.gettempdir(), "prepared_scene.usd")
            success, error = asyncio.get_event_loop().run_until_complete(
                omni.usd.get_context().export_as_stage_async(tmp_usd)
            )
            if success:
                os.makedirs(SAVE_SCENE_TO, exist_ok=True)
                save_scene_as_contained_usd(tmp_usd, SAVE_SCENE_TO)
                os.remove(tmp_usd)
            else:
                carb.log_error(f"Scene export failed: {error}")

        # ----- Spawn drone OmniGraph -----
        # This only creates the graph topology. The actual drone + PX4
        # backend are created by compute_base on the first Play tick.

        graph_handle = spawn_px4_multirotor_node(
            pegasus_node_name="PX4Multirotor",
            drone_prim="/World/base_link",
            robot_name="robot_1",
            vehicle_id=1,   # MAVLink port = 14540 + vehicle_id
            domain_id=1,    # ROS 2 domain ID — match vehicle_id by convention
            usd_file=DRONE_USD,
            init_pos=[SPAWN_X, SPAWN_Y, 0.07],
            init_orient=SPAWN_ORIENT,
        )

        # Add a ZED stereo camera subgraph to the drone
        add_zed_stereo_camera_subgraph(
            parent_graph_handle=graph_handle,
            drone_prim="/World/base_link",
            robot_name="robot_1",
            camera_name="ZEDCamera",
            camera_offset=[0.2, 0.0, -0.05],       # X, Y, Z offset from base_link
            camera_rotation_offset=[0.0, 0.0, 0.0], # roll, pitch, yaw in degrees
        )

        # Add an RTX OmniLidar subgraph to the drone (config + variant via alias)
        # ISAAC_SIM_LIDAR_CONFIG=none: no lidar. Its RigidBodyAPI has no mass set and no
        # collider, so PhysX gives it the 1 kg default, fixed-jointed to the body.
        lidar_config, lidar_min_range = resolve_lidar_from_env()
        if lidar_config.lower() == "none":
            carb.log_warn("ISAAC_SIM_LIDAR_CONFIG=none: no lidar attached.")
        else:
            add_rtx_lidar_subgraph(
                parent_graph_handle=graph_handle,
                drone_prim="/World/base_link",
                robot_name="robot_1",
                lidar_config=lidar_config,
                lidar_topic_name="point_cloud_raw",
                lidar_offset=[0.0, 0.0, 0.025],  # X, Y, Z offset from drone base_link
                lidar_rotation_offset=[0.0, 0.0, 0.0],
                min_range=lidar_min_range,
            )

        self.play_on_start = os.environ.get("PLAY_SIM_ON_START", "true").lower() == "true"

    def run(self):

        if self.play_on_start:
            self.timeline.play()
        else:
            self.timeline.stop()

        app = omni.kit.app.get_app()
        _tp = os.environ.get("PUBLISH_TRUE_POSE", "")
        true_pose = TruePoseLogger("/isaac-sim/AirStack/robot/ros_ws/scratch/true_pose.csv" if _tp.lower() == "true" else _tp) if _tp else None
        _ts = os.environ.get("ISAAC_SIM_THRUST_SCALE", "").strip()
        thrust = ThrustScaler(float(_ts)) if _ts else None
        while simulation_app.is_running():
            # File → Save re-opens the stage, which invalidates the World.
            # Fall back to app.update() until the extension re-creates it.
            world = World.instance()
            if world is not None and hasattr(world, '_scene'):
                world.step(render=True)
                if true_pose is not None:
                    true_pose.publish()
                if thrust is not None:
                    thrust.apply()
                if world is not self.world:
                    self.world = world
                    self.pg._world = world
            else:
                app.update()

        carb.log_warn("Closing simulation.")
        self.timeline.stop()
        simulation_app.close()


class ThrustScaler:
    """Optional: multiply every rotor's thrust constant (T = k omega^2) by
    ISAAC_SIM_THRUST_SCALE once the vehicle exists; unset -> unchanged.

    Pegasus maps the PX4 motor command u to omega = 1000 u + 100 (max 1100 rad/s),
    so thrust-to-weight = (1100 / omega_hover)^2 and scaling k by s multiplies it by s.
    The vehicle is built by the graph on the first Play tick, hence the polling.
    """

    def __init__(self, scale):
        self.scale = scale
        self.done = False
        self.timeline = omni.timeline.get_timeline_interface()

    def apply(self):
        if self.done or not self.timeline.is_playing():
            return
        from pegasus.simulator.logic.vehicle_manager import VehicleManager
        vehicles = VehicleManager.get_vehicle_manager().vehicles
        if not vehicles:
            return
        for name, v in vehicles.items():
            curve = v._thrusters
            curve._rotor_constant = [k * self.scale for k in curve._rotor_constant]
            carb.log_warn("ThrustScaler %s: rotor_constant x%.4f -> %s" % (name, self.scale, curve._rotor_constant))
        self.done = True


class TruePoseLogger:
    """Optional: log the simulator's true base_link world pose to a CSV file.

    Enabled with PUBLISH_TRUE_POSE=<path> (any non-empty value other than "true" is
    the path; "true" uses the default). Columns: t (timeline s), x, y, z, qx, qy, qz, qw,
    wall (s), ros_t (the simulation time the ROS /clock and message stamps carry), vx, vy, vz
    (world-frame linear velocity, m/s), wx, wy, wz (body-frame FLU angular velocity, rad/s).
    PX4's groundtruth uORB topic is not populated on this path, and an in-process
    rclpy publisher conflicts with the bridge's rclpy, so a file is the simplest
    true-state source for tracking studies.
    """

    def __init__(self, path, prim_path="/World/base_link"):
        self.f = open(path, "w", buffering=1)
        self.f.write("t,x,y,z,qx,qy,qz,qw,wall,ros_t,vx,vy,vz,wx,wy,wz\n")
        self.prim_path = prim_path
        self.timeline = omni.timeline.get_timeline_interface()
        self.announced = False
        from isaacsim.core.nodes.bindings import _isaacsim_core_nodes
        self.core_nodes = _isaacsim_core_nodes.acquire_interface()  # get_sim_time(): the ROS clock source

    def publish(self):
        # Read Pegasus' physics state (rigid body from the dc interface): this is the
        # truth PX4 is fed. The USD prim at /World/base_link is not updated by physics.
        from pegasus.simulator.logic.vehicle_manager import VehicleManager
        vehicles = VehicleManager.get_vehicle_manager().vehicles
        if not vehicles or not self.timeline.is_playing():
            return
        if not self.announced:
            carb.log_warn("TruePoseLogger vehicles: %s" % list(vehicles.keys()))
            self.announced = True
        v = vehicles.get(self.prim_path) or next(iter(vehicles.values()))
        p, q = v.state.position, v.state.attitude  # q = [qx, qy, qz, qw]
        lv, av = v.state.linear_velocity, v.state.angular_velocity  # world ENU; body FLU
        self.f.write("%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n" % (
            self.timeline.get_current_time(), p[0], p[1], p[2], q[0], q[1], q[2], q[3], time.time(),
            self.core_nodes.get_sim_time(), lv[0], lv[1], lv[2], av[0], av[1], av[2]))


def main():
    pg_app = PegasusApp()
    pg_app.run()


if __name__ == "__main__":
    main()