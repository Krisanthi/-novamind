#!/usr/bin/env python3
"""State Manager Node for NovaMind.

This node maintains a comprehensive representation of the robot's state,
aggregating data from odometry, mission execution, scene context, and
voice commands. It simulates battery drain/recharge and publishes the
full robot state as JSON at a configurable rate.
"""

import json
import math
import time
from typing import Any, Dict, List, Optional

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from std_srvs.srv import Trigger


class StateManagerNode(Node):
    """ROS 2 node that maintains and publishes the full robot state.

    Aggregates data from multiple sources (odometry, execution status,
    scene context, voice commands) into a unified state representation.
    Simulates battery drain and recharge, and publishes the state as
    JSON on a timer.

    Attributes:
        pose_x: Robot X position in meters.
        pose_y: Robot Y position in meters.
        pose_z: Robot Z position in meters.
        orientation_x: Quaternion X component.
        orientation_y: Quaternion Y component.
        orientation_z: Quaternion Z component.
        orientation_w: Quaternion W component.
        battery_percentage: Simulated battery level (0-100).
        current_mission: Current mission identifier.
        mission_status: Status of the current mission.
        obstacle_list: List of detected obstacles from scene context.
        linear_velocity_x: Robot linear velocity (m/s).
        linear_velocity_y: Robot lateral velocity (m/s).
        angular_velocity_z: Robot angular velocity (rad/s).
        current_command: Last received voice command.
        last_command_time: Timestamp of last voice command.
    """

    # Dock position for battery recharge simulation
    DOCK_X: float = 0.0
    DOCK_Y: float = 0.0
    DOCK_PROXIMITY_THRESHOLD: float = 0.5  # meters
    RECHARGE_MULTIPLIER: float = 5.0

    def __init__(self) -> None:
        """Initialize the StateManagerNode with parameters, state, and ROS interfaces."""
        super().__init__('state_manager')

        # Declare parameters
        self.declare_parameter('battery_drain_rate', 0.01)
        self.declare_parameter('initial_battery', 100.0)
        self.declare_parameter('publish_rate', 2.0)
        self.declare_parameter('low_battery_threshold', 20.0)

        # Read parameters
        self._battery_drain_rate: float = self.get_parameter('battery_drain_rate').value
        self._initial_battery: float = self.get_parameter('initial_battery').value
        self._publish_rate: float = self.get_parameter('publish_rate').value
        self._low_battery_threshold: float = self.get_parameter('low_battery_threshold').value

        # Initialize robot state
        self._pose_x: float = 0.0
        self._pose_y: float = 0.0
        self._pose_z: float = 0.0
        self._orientation_x: float = 0.0
        self._orientation_y: float = 0.0
        self._orientation_z: float = 0.0
        self._orientation_w: float = 1.0

        self._battery_percentage: float = self._initial_battery
        self._current_mission: str = ''
        self._mission_status: str = 'IDLE'
        self._obstacle_list: List[Dict[str, Any]] = []

        self._linear_velocity_x: float = 0.0
        self._linear_velocity_y: float = 0.0
        self._angular_velocity_z: float = 0.0

        self._current_command: str = ''
        self._last_command_time: float = 0.0

        # Battery simulation timing
        self._last_battery_update: float = time.time()
        self._low_battery_warned: bool = False

        # Publisher
        self._state_pub = self.create_publisher(String, '/robot_state', 10)

        # Subscribers
        self._odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self._odom_callback,
            10,
        )
        self._execution_status_sub = self.create_subscription(
            String,
            '/execution_status',
            self._execution_status_callback,
            10,
        )
        self._scene_context_sub = self.create_subscription(
            String,
            '/scene_context',
            self._scene_context_callback,
            10,
        )
        self._voice_command_sub = self.create_subscription(
            String,
            '/voice_command',
            self._voice_command_callback,
            10,
        )

        # Service
        self._get_state_srv = self.create_service(
            Trigger,
            '/get_state',
            self._get_state_callback,
        )

        # Timer for publishing state and simulating battery
        timer_period: float = 1.0 / self._publish_rate if self._publish_rate > 0 else 0.5
        self._state_timer = self.create_timer(timer_period, self._publish_state)

        self.get_logger().info(
            f'StateManagerNode initialized. Publishing at {self._publish_rate} Hz. '
            f'Battery starts at {self._initial_battery}%.'
        )

    def _odom_callback(self, msg: Odometry) -> None:
        """Update robot pose and velocity from odometry data.

        Extracts position, orientation (quaternion), and twist (linear and
        angular velocities) from the Odometry message.

        Args:
            msg: ROS Odometry message from the robot's odometry source.
        """
        self._pose_x = msg.pose.pose.position.x
        self._pose_y = msg.pose.pose.position.y
        self._pose_z = msg.pose.pose.position.z

        self._orientation_x = msg.pose.pose.orientation.x
        self._orientation_y = msg.pose.pose.orientation.y
        self._orientation_z = msg.pose.pose.orientation.z
        self._orientation_w = msg.pose.pose.orientation.w

        self._linear_velocity_x = msg.twist.twist.linear.x
        self._linear_velocity_y = msg.twist.twist.linear.y
        self._angular_velocity_z = msg.twist.twist.angular.z

    def _execution_status_callback(self, msg: String) -> None:
        """Update mission state from execution status messages.

        Parses the JSON status message to extract mission_id and status
        fields, updating the node's internal mission tracking state.

        Args:
            msg: ROS String message containing JSON-encoded execution status.
                Expected keys: mission_id, status.
        """
        try:
            data: Dict[str, Any] = json.loads(msg.data)
            self._current_mission = data.get('mission_id', self._current_mission)
            self._mission_status = data.get('status', self._mission_status)
            self.get_logger().debug(
                f'Mission update: {self._current_mission} -> {self._mission_status}'
            )
        except json.JSONDecodeError as e:
            self.get_logger().warn(f'Failed to parse execution status JSON: {e}')

    def _scene_context_callback(self, msg: String) -> None:
        """Update obstacle list from scene context data.

        Parses the JSON scene context and extracts the list of detected
        objects to maintain an up-to-date obstacle representation.

        Args:
            msg: ROS String message containing JSON-encoded scene context.
                Expected key: objects (list of detection dicts).
        """
        try:
            data: Dict[str, Any] = json.loads(msg.data)
            self._obstacle_list = data.get('objects', [])
            self.get_logger().debug(
                f'Scene context updated: {len(self._obstacle_list)} object(s).'
            )
        except json.JSONDecodeError as e:
            self.get_logger().warn(f'Failed to parse scene context JSON: {e}')

    def _voice_command_callback(self, msg: String) -> None:
        """Update current voice command and timestamp.

        Stores the received voice command string and records the time
        it was received for staleness tracking.

        Args:
            msg: ROS String message containing the voice command text.
        """
        self._current_command = msg.data
        self._last_command_time = time.time()
        self.get_logger().info(f'Voice command received: "{self._current_command}"')

    def _publish_state(self) -> None:
        """Publish the full robot state as JSON on the /robot_state topic.

        Called by the timer at the configured publish_rate. First simulates
        battery drain/recharge, then assembles the complete state dictionary
        and publishes it as a JSON string.
        """
        # Simulate battery before publishing
        self._simulate_battery()

        state: Dict[str, Any] = {
            'pose': {
                'x': round(self._pose_x, 4),
                'y': round(self._pose_y, 4),
                'z': round(self._pose_z, 4),
                'orientation': {
                    'x': round(self._orientation_x, 6),
                    'y': round(self._orientation_y, 6),
                    'z': round(self._orientation_z, 6),
                    'w': round(self._orientation_w, 6),
                },
                'yaw': round(self._get_yaw_from_quaternion(None), 4),
            },
            'battery_percentage': round(self._battery_percentage, 2),
            'current_mission': self._current_mission,
            'mission_status': self._mission_status,
            'obstacles': self._obstacle_list,
            'velocity': {
                'linear_x': round(self._linear_velocity_x, 4),
                'linear_y': round(self._linear_velocity_y, 4),
                'angular_z': round(self._angular_velocity_z, 4),
            },
            'current_command': self._current_command,
            'last_command_time': self._last_command_time,
            'timestamp': time.time(),
        }

        state_msg = String()
        state_msg.data = json.dumps(state)
        self._state_pub.publish(state_msg)

    def _get_state_callback(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """Handle /get_state service requests.

        Returns the current robot state as a JSON string in the service
        response message field. Always succeeds.

        Args:
            request: Trigger service request (empty).
            response: Trigger service response to populate.

        Returns:
            Populated Trigger.Response with success=True and the full
            robot state as a JSON string in the message field.
        """
        # Simulate battery to get the latest value
        self._simulate_battery()

        state: Dict[str, Any] = {
            'pose': {
                'x': round(self._pose_x, 4),
                'y': round(self._pose_y, 4),
                'z': round(self._pose_z, 4),
                'orientation': {
                    'x': round(self._orientation_x, 6),
                    'y': round(self._orientation_y, 6),
                    'z': round(self._orientation_z, 6),
                    'w': round(self._orientation_w, 6),
                },
                'yaw': round(self._get_yaw_from_quaternion(None), 4),
            },
            'battery_percentage': round(self._battery_percentage, 2),
            'current_mission': self._current_mission,
            'mission_status': self._mission_status,
            'obstacles': self._obstacle_list,
            'velocity': {
                'linear_x': round(self._linear_velocity_x, 4),
                'linear_y': round(self._linear_velocity_y, 4),
                'angular_z': round(self._angular_velocity_z, 4),
            },
            'current_command': self._current_command,
            'last_command_time': self._last_command_time,
            'timestamp': time.time(),
        }

        response.success = True
        response.message = json.dumps(state)
        self.get_logger().debug('State requested via /get_state service.')
        return response

    def _simulate_battery(self) -> None:
        """Simulate battery drain and recharge based on elapsed time.

        Decreases the battery percentage by battery_drain_rate per second.
        If the robot is within DOCK_PROXIMITY_THRESHOLD of the dock position,
        the battery recharges at RECHARGE_MULTIPLIER times the drain rate.
        Logs a warning when battery drops below low_battery_threshold.
        Battery is clamped between 0.0 and 100.0.
        """
        current_time: float = time.time()
        elapsed: float = current_time - self._last_battery_update
        self._last_battery_update = current_time

        if elapsed <= 0.0:
            return

        # Check if robot is near the dock for recharging
        distance_to_dock: float = math.sqrt(
            (self._pose_x - self.DOCK_X) ** 2
            + (self._pose_y - self.DOCK_Y) ** 2
        )

        if distance_to_dock <= self.DOCK_PROXIMITY_THRESHOLD:
            # Recharge: increase battery
            recharge_amount: float = (
                self._battery_drain_rate * self.RECHARGE_MULTIPLIER * elapsed
            )
            self._battery_percentage = min(
                100.0, self._battery_percentage + recharge_amount
            )
            if self._battery_percentage >= self._low_battery_threshold:
                self._low_battery_warned = False
        else:
            # Drain: decrease battery
            drain_amount: float = self._battery_drain_rate * elapsed
            self._battery_percentage = max(
                0.0, self._battery_percentage - drain_amount
            )

        # Low battery warning
        if (
            self._battery_percentage < self._low_battery_threshold
            and not self._low_battery_warned
        ):
            self.get_logger().warn(
                f'LOW BATTERY WARNING: {self._battery_percentage:.1f}% '
                f'(threshold: {self._low_battery_threshold:.1f}%)'
            )
            self._low_battery_warned = True

        # Critical battery warning at 5%
        if self._battery_percentage < 5.0:
            self.get_logger().error(
                f'CRITICAL BATTERY: {self._battery_percentage:.1f}%. '
                f'Robot should return to dock immediately!'
            )

    def _get_yaw_from_quaternion(self, q: Any) -> float:
        """Extract yaw angle from the robot's current orientation quaternion.

        Converts the quaternion orientation to a yaw (rotation around Z axis)
        using the standard atan2 formula. If a quaternion object is provided
        it is used; otherwise the node's stored orientation values are used.

        Args:
            q: An object with x, y, z, w attributes representing a quaternion,
               or None to use the node's current stored orientation.

        Returns:
            Yaw angle in radians, range [-pi, pi].
        """
        if q is not None:
            qx: float = q.x
            qy: float = q.y
            qz: float = q.z
            qw: float = q.w
        else:
            qx = self._orientation_x
            qy = self._orientation_y
            qz = self._orientation_z
            qw = self._orientation_w

        # Yaw (rotation around Z axis)
        siny_cosp: float = 2.0 * (qw * qz + qx * qy)
        cosy_cosp: float = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw: float = math.atan2(siny_cosp, cosy_cosp)

        return yaw


def main(args: Optional[List[str]] = None) -> None:
    """Entry point for the StateManagerNode.

    Initializes ROS 2, creates the node, spins it, and handles
    graceful shutdown.

    Args:
        args: Command-line arguments passed to rclpy.init.
    """
    rclpy.init(args=args)
    node = StateManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('StateManagerNode interrupted by user.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
