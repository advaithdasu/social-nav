"""goal_publisher: publish a latched /goal_pose (odom frame) from parameters.

The sim already publishes the scenario goal; use this to override it by hand:
  ros2 run socialnav_ros goal_publisher --ros-args -p x:=8.0 -p y:=3.0
"""

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


class GoalPublisher(Node):
    def __init__(self):
        super().__init__("goal_publisher")
        self.declare_parameter("x", 10.0)
        self.declare_parameter("y", 0.0)
        self.declare_parameter("frame_id", "odom")
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(PoseStamped, "/goal_pose", qos)
        msg = PoseStamped()
        msg.header.frame_id = self.get_parameter("frame_id").value
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = float(self.get_parameter("x").value)
        msg.pose.position.y = float(self.get_parameter("y").value)
        msg.pose.orientation.w = 1.0
        self.pub.publish(msg)
        self.get_logger().info(f"published goal ({msg.pose.position.x}, {msg.pose.position.y}) in {msg.header.frame_id}")


def main(args=None):
    rclpy.init(args=args)
    node = GoalPublisher()
    try:
        rclpy.spin(node)  # stay alive so late joiners get the latched goal
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
