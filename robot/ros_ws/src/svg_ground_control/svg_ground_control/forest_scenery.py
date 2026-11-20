"""Forest backdrop for the 3D views: a floor and trees on ``/svg/viz/scenery``.

    ros2 run svg_ground_control forest_scenery
    ros2 launch svg_ground_control ground_control.launch.py scenery:=forest ...

Publishes one ``visualization_msgs/MarkerArray`` (a ground quad and every
tree in a single TRIANGLE_LIST marker) for RViz and Foxglove. The layout comes
from ``forest.py`` and is the one the Isaac launcher builds with
``SVG_SCENERY=forest`` and the same seed, so both views agree.

Purely decorative: the trees stand outside the clearing (``clear_low``..
``clear_high`` grown by ``margin_m``; set them to the geofence footprint), are
not obstacles to anything, and the node commands nothing -- it is as safe next
to real drones as it is in simulation.

The topic is latched (transient local) and re-sent every ``republish_s``
seconds, so a view or a bag that starts later still gets it; 0 = once only.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from svg_ground_control import forest


class ForestScenery(Node):

    def __init__(self, **kwargs):
        super().__init__('forest_scenery', **kwargs)
        self.declare_parameter('seed', forest.DEFAULT_SEED)
        self.declare_parameter('clear_low', list(forest.DEFAULT_CLEAR_LOW))
        self.declare_parameter('clear_high', list(forest.DEFAULT_CLEAR_HIGH))
        self.declare_parameter('margin_m', forest.DEFAULT_MARGIN)
        self.declare_parameter('extent_m', forest.DEFAULT_EXTENT)
        self.declare_parameter('tree_count', forest.DEFAULT_COUNT)
        self.declare_parameter('draw_ground', True)
        self.declare_parameter('topic', '/svg/viz/scenery')
        self.declare_parameter('frame', 'map')
        self.declare_parameter('republish_s', 5.0)

        layout = dict(
            seed=int(self.get_parameter('seed').value),
            clear_low=list(self.get_parameter('clear_low').value),
            clear_high=list(self.get_parameter('clear_high').value),
            margin=float(self.get_parameter('margin_m').value),
            extent=float(self.get_parameter('extent_m').value))
        self.trees = forest.forest_layout(
            count=int(self.get_parameter('tree_count').value), **layout)
        self.frame = str(self.get_parameter('frame').value)
        self.message = self.build(
            layout, bool(self.get_parameter('draw_ground').value))

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(
            MarkerArray, str(self.get_parameter('topic').value), qos)
        self.publish()
        period = float(self.get_parameter('republish_s').value)
        if period > 0.0:
            self.create_timer(period, self.publish)
        self.get_logger().info(
            f'forest: {len(self.trees)} trees (seed {layout["seed"]}) around the '
            f'clearing {layout["clear_low"]}..{layout["clear_high"]} + '
            f'{layout["margin"]} m on {self.get_parameter("topic").value} '
            '(visual only)')

    def build(self, layout: dict, draw_ground: bool) -> MarkerArray:
        arr = MarkerArray()
        if draw_ground:
            corners = forest.ground_quad(
                layout['clear_low'], layout['clear_high'], layout['margin'],
                layout['extent'])
            ground = self._triangles('ground', 0)
            for i in (0, 1, 2, 0, 2, 3):
                ground.points.append(Point(x=float(corners[i][0]),
                                           y=float(corners[i][1]),
                                           z=float(corners[i][2])))
            ground.color = ColorRGBA(r=forest.GROUND[0], g=forest.GROUND[1],
                                     b=forest.GROUND[2], a=1.0)
            arr.markers.append(ground)
        verts, faces, colours = forest.forest_mesh(self.trees)
        trees = self._triangles('trees', 1)
        trees.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        # Cheap shading: the 3D views draw markers unlit, so darken each face
        # by how far its normal points away from a fixed sun direction.
        sun = np.array([0.35, 0.25, 0.9])
        sun /= np.linalg.norm(sun)
        for face, rgb in zip(faces, colours):
            tri = verts[face]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            norm = float(np.linalg.norm(normal))
            light = 0.62 + 0.38 * max(0.0, float(normal @ sun) / norm) if norm > 0 else 1.0
            c = ColorRGBA(r=float(rgb[0] * light), g=float(rgb[1] * light),
                          b=float(rgb[2] * light), a=1.0)
            for p in tri:
                trees.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
                trees.colors.append(c)
        arr.markers.append(trees)
        return arr

    def _triangles(self, ns: str, marker_id: int) -> Marker:
        m = Marker()
        m.header.frame_id = self.frame
        m.ns = ns
        m.id = marker_id
        m.type = Marker.TRIANGLE_LIST
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 1.0
        return m

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        for m in self.message.markers:
            m.header.stamp = stamp
        self.pub.publish(self.message)


def main(args=None):
    rclpy.init(args=args)
    node = ForestScenery()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
