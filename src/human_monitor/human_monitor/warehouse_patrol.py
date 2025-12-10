import math
from typing import List

import rclpy
from rclpy.duration import Duration
from rclpy.time import Time

from geometry_msgs.msg import PoseStamped, Quaternion
from nav2_simple_commander.robot_navigator import BasicNavigator


def yaw_to_quaternion(yaw: float) -> Quaternion:
    """Convert a yaw angle (rad) to a geometry_msgs/Quaternion."""
    q = Quaternion()
    q.w = math.cos(yaw / 2.0)
    q.z = math.sin(yaw / 2.0)
    q.x = 0.0
    q.y = 0.0
    return q


def make_pose(x: float, y: float, yaw: float, frame: str = 'map') -> PoseStamped:
    pose = PoseStamped()
    pose.header.frame_id = frame
    pose.header.stamp = Time().to_msg()
    pose.pose.position.x = x
    pose.pose.position.y = y
    pose.pose.position.z = 0.0
    pose.pose.orientation = yaw_to_quaternion(yaw)
    return pose


def main():
    rclpy.init()

    navigator = BasicNavigator()

    # Initial pose from assignment: x=2.12, y=-21.3, yaw=1.57
    initial_pose = make_pose(2.12, -21.3, 1.57)
    navigator.setInitialPose(initial_pose)

    # Wait for Nav2 to be ready
    navigator.waitUntilNav2Active()

    # Define waypoints to patrol the warehouse.
    # NOTE: You can adjust these later to better cover the humans' locations.
    waypoints: List[PoseStamped] = [
        make_pose(2.12, -21.3, 1.57),    # starting area
        make_pose(5.0, -21.0, 0.0),      # move forward along aisle
        make_pose(5.0, -18.0, -1.57),    # turn towards shelves / humans
        make_pose(2.0, -18.0, 3.14),     # come back along adjacent aisle
    ]

    navigator.info('Starting warehouse patrol with {} waypoints'.format(len(waypoints)))

    nav_start_time = navigator.get_clock().now()
    navigator.followWaypoints(waypoints)

    while not navigator.isTaskComplete():
        feedback = navigator.getFeedback()
        if feedback is not None:
            elapsed = navigator.get_clock().now() - nav_start_time
            if elapsed > Duration(seconds=5.0):
                navigator.info('Current waypoint: {}'.format(feedback.current_waypoint))

    result = navigator.getResult()
    navigator.info('Warehouse patrol finished with result: {}'.format(result))

    navigator.lifecycleShutdown()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

