import math
from typing import List, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseWithCovarianceStamped


def yaw_from_quaternion(q) -> float:
    """Extract yaw (rotation around z) from a quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class HumanMonitorNode(Node):
    """
    Node that compares the static map with the current laser scan and robot pose.

    It looks for places where the laser sees an obstacle even though the map says
    the space is free. These “unexpected obstacles” are treated as candidate
    human positions. The node clusters those points and prints the cluster
    centers as estimated human locations.
    """

    def __init__(self):
        super().__init__('human_monitor_node')

        # Data holders
        self.map: OccupancyGrid | None = None
        self.latest_scan: LaserScan | None = None
        self.latest_pose: PoseWithCovarianceStamped | None = None

        # Flags so we only print "got X" once
        self.got_map = False
        self.got_scan = False
        self.got_pose = False

        # QoS profiles
        # /map is latched / transient_local from map_server
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )

        # /scan is usually best-effort, volatile
        scan_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )

        # /amcl_pose is reliable, volatile
        pose_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )

        # Subscribers
        self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            map_qos,
        )
        self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            scan_qos,
        )
        self.create_subscription(
            PoseWithCovarianceStamped,
            '/amcl_pose',
            self.pose_callback,
            pose_qos,
        )

        # Periodic timer to check environment
        self.timer = self.create_timer(1.0, self.check_environment)

        self.get_logger().info('human_monitor_node started. Waiting for map, scan, and amcl_pose...')

    # ----------------------------------------------------------------------
    # Callbacks
    # ----------------------------------------------------------------------
    def map_callback(self, msg: OccupancyGrid):
        self.map = msg
        if not self.got_map:
            self.got_map = True
            self.get_logger().info(
                f'Received /map (size: {msg.info.width} x {msg.info.height}, resolution: {msg.info.resolution:.3f})'
            )

    def scan_callback(self, msg: LaserScan):
        self.latest_scan = msg
        if not self.got_scan:
            self.got_scan = True
            self.get_logger().info(
                f'Received /scan (angle range: {msg.angle_min:.2f} to {msg.angle_max:.2f}, {len(msg.ranges)} beams)'
            )

    def pose_callback(self, msg: PoseWithCovarianceStamped):
        self.latest_pose = msg
        if not self.got_pose:
            self.got_pose = True
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            yaw = yaw_from_quaternion(msg.pose.pose.orientation)
            self.get_logger().info(
                f'Received /amcl_pose at approx (x={x:.2f}, y={y:.2f}, yaw={yaw:.2f})'
            )

    # ----------------------------------------------------------------------
    # Core logic
    # ----------------------------------------------------------------------
    def check_environment(self):
        """Compare the expected environment (map) with the laser scan."""
        if self.map is None or self.latest_scan is None or self.latest_pose is None:
            # Still waiting for all data; print a little hint occasionally
            missing = []
            if self.map is None:
                missing.append('map')
            if self.latest_scan is None:
                missing.append('scan')
            if self.latest_pose is None:
                missing.append('amcl_pose')
            self.get_logger().debug(f'Waiting for: {", ".join(missing)}')
            return

        # Extract robot pose (x, y, yaw) in the map frame
        pose = self.latest_pose.pose.pose
        robot_x = pose.position.x
        robot_y = pose.position.y
        robot_yaw = yaw_from_quaternion(pose.orientation)

        # Map metadata
        map_info = self.map.info
        origin_x = map_info.origin.position.x
        origin_y = map_info.origin.position.y
        resolution = map_info.resolution
        width = map_info.width
        height = map_info.height
        map_data = self.map.data  # list of int8 values in row-major order

        scan = self.latest_scan
        unexpected_points: List[Tuple[float, float]] = []

        max_valid_range = scan.range_max * 0.98  # small margin

        angle = scan.angle_min
        for r in scan.ranges:
            if math.isinf(r) or math.isnan(r):
                angle += scan.angle_increment
                continue

            # Ignore very long readings that hit nothing
            if r > max_valid_range or r <= scan.range_min:
                angle += scan.angle_increment
                continue

            # Global angle = robot yaw + laser angle
            global_angle = robot_yaw + angle

            # Hit position in map frame
            hit_x = robot_x + r * math.cos(global_angle)
            hit_y = robot_y + r * math.sin(global_angle)

            # Convert to map index
            mx = int((hit_x - origin_x) / resolution)
            my = int((hit_y - origin_y) / resolution)

            if 0 <= mx < width and 0 <= my < height:
                idx = my * width + mx
                cell = map_data[idx]

                # 1) Ignore junk very close to the robot and at max range
                if r < scan.range_min + 0.2:
                    continue
                if r > scan.range_max - 0.5:
                    continue
                # 2) Only treat cells that the MAP thinks are FREE as candidate
                #    (ignore unknown and already-occupied cells)
                if cell < 0 or cell >= 50:
                    continue

                # 3) Ignore objects unrealistically close or far from robot
                dist_from_robot = math.hypot(hit_x - robot_x, hit_y - robot_y)
                if dist_from_robot < 0.8 or dist_from_robot > 8.0:
                    continue

                # 4) If we got here: map says FREE but laser sees an obstacle → unexpected
                unexpected_points.append((hit_x, hit_y))

            angle += scan.angle_increment

        if not unexpected_points:
            self.get_logger().info('No significant environment changes detected (no unexpected obstacles).')
            return

        # Cluster the points into groups that might be humans
        centers = self.cluster_points(unexpected_points, radius=0.8)

        if not centers:
            self.get_logger().info('No clear human-sized clusters detected yet.')
            return

        # We expect at most two humans, so show up to two clusters.
        centers = centers[:2]

        if centers:
            self.get_logger().warn("Environment change detected! Candidate human positions at: " + ", ".join(f"({x:.2f}, {y:.2f})" for x, y in centers))

    # ----------------------------------------------------------------------
    # Simple clustering
    # ----------------------------------------------------------------------
    def cluster_points(self, points, radius=0.8):
        """Group nearby points into clusters and return cluster centers."""
        if not points:
            return []

        clusters = []
        for p in points:
            added = False
            for cluster in clusters:
                # check if this point is close to any point in the cluster
                for cp in cluster:
                    dx = p[0] - cp[0]
                    dy = p[1] - cp[1]
                    if dx * dx + dy * dy <= radius * radius:
                        cluster.append(p)
                        added = True
                        break
                if added:
                    break
            if not added:
                clusters.append([p])

        # Require a minimum number of hits so small noise doesn't count as "human"
        min_cluster_size = 20  # increase if still too many false positives

        centers = []
        for cluster in clusters:
            if len(cluster) < min_cluster_size:
                continue
            sx = sum(p[0] for p in cluster)
            sy = sum(p[1] for p in cluster)
            n = len(cluster)
            centers.append((sx / n, sy / n))
        return centers


def main(args=None):
    rclpy.init(args=args)
    node = HumanMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

