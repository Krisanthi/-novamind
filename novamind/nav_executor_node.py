#!/usr/bin/env python3
"""Navigation Executor Node for NovaMind.

This node receives validated mission plans, converts them to Nav2 goals,
and executes waypoints sequentially using the Nav2 Simple Commander API.
It supports mission queuing, retry with reduced velocity, and cancellation.
"""

import collections
import json
import math
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, String
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult


class NavExecutorNode(Node):
    """ROS 2 node that executes navigation missions using Nav2.

    This node subscribes to validated mission plans containing waypoints,
    queues them, and executes each waypoint sequentially via Nav2's
    BasicNavigator. It publishes execution progress on /execution_status
    and supports mission cancellation and retry with reduced velocity.

    Attributes:
        navigator: BasicNavigator instance for Nav2 interaction.
        mission_queue: Thread-safe deque of pending missions.
        current_mission_active: Flag indicating if a mission is running.
        cancel_requested: Flag indicating cancellation was requested.
    """

    def __init__(self) -> None:
        """Initialize the NavExecutorNode with parameters, publishers, and subscribers."""
        super().__init__('nav_executor')

        # Declare parameters
        self.declare_parameter('use_sim_time', True)
        self.declare_parameter('retry_on_failure', True)
        self.declare_parameter('reduced_velocity_factor', 0.5)
        self.declare_parameter('goal_timeout', 60.0)
        self.declare_parameter('waypoint_reached_threshold', 0.3)

        # Read parameters
        self._retry_on_failure: bool = self.get_parameter('retry_on_failure').value
        self._reduced_velocity_factor: float = self.get_parameter('reduced_velocity_factor').value
        self._goal_timeout: float = self.get_parameter('goal_timeout').value
        self._waypoint_reached_threshold: float = self.get_parameter('waypoint_reached_threshold').value

        # Mission queue and state
        self._mission_queue: Deque[Dict[str, Any]] = collections.deque()
        self._current_mission_active: bool = False
        self._cancel_requested: bool = False
        self._mission_lock: threading.Lock = threading.Lock()
        self._execution_thread: Optional[threading.Thread] = None

        # Publisher
        self._status_pub = self.create_publisher(String, '/execution_status', 10)

        # Subscribers
        self._plan_sub = self.create_subscription(
            String,
            '/validated_plan',
            self._validated_plan_callback,
            10,
        )
        self._cancel_sub = self.create_subscription(
            Bool,
            '/cancel_mission',
            self._cancel_mission_callback,
            10,
        )

        # Initialize BasicNavigator
        self.get_logger().info('Initializing BasicNavigator and waiting for Nav2...')
        self._navigator = BasicNavigator()
        self._navigator.waitUntilNav2Active()
        self.get_logger().info('Nav2 is active. NavExecutorNode ready.')

    def _validated_plan_callback(self, msg: String) -> None:
        """Handle incoming validated mission plans.

        Parses the JSON plan, assigns a mission ID if not present,
        queues the mission, and starts execution if idle.

        Args:
            msg: ROS String message containing JSON-encoded mission plan.
                Expected format: {"mission_id": "...", "waypoints": [{x, y, theta}, ...]}
        """
        try:
            plan: Dict[str, Any] = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f'Failed to parse validated plan JSON: {e}')
            return

        if 'waypoints' not in plan or not isinstance(plan['waypoints'], list):
            self.get_logger().error('Invalid plan: missing or invalid "waypoints" field.')
            return

        if 'mission_id' not in plan:
            plan['mission_id'] = str(uuid.uuid4())[:8]

        self.get_logger().info(
            f'Received mission {plan["mission_id"]} with '
            f'{len(plan["waypoints"])} waypoint(s). Queuing...'
        )

        with self._mission_lock:
            self._mission_queue.append(plan)

        self._start_execution_if_idle()

    def _cancel_mission_callback(self, msg: Bool) -> None:
        """Handle emergency stop / cancel mission requests.

        When a True value is received, cancels the current navigation task
        and clears all queued missions.

        Args:
            msg: ROS Bool message; True triggers cancellation.
        """
        if msg.data:
            self.get_logger().warn('Cancel mission request received!')
            self._cancel_all_missions()

    def _start_execution_if_idle(self) -> None:
        """Start a new mission execution thread if no mission is currently active.

        Checks whether the execution thread is alive. If not, pops the next
        mission from the queue and launches a new thread to execute it.
        """
        with self._mission_lock:
            if self._current_mission_active:
                self.get_logger().info('Mission already active; new mission remains queued.')
                return
            if not self._mission_queue:
                return
            plan = self._mission_queue.popleft()
            self._current_mission_active = True
            self._cancel_requested = False

        self._execution_thread = threading.Thread(
            target=self._execute_mission,
            args=(plan,),
            daemon=True,
        )
        self._execution_thread.start()

    def _create_pose_stamped(self, x: float, y: float, theta: float) -> PoseStamped:
        """Create a PoseStamped message from x, y, and yaw angle.

        Converts the yaw angle (theta) to a quaternion for the orientation
        component of the pose. The frame is set to 'map'.

        Args:
            x: X position in meters.
            y: Y position in meters.
            theta: Yaw angle in radians.

        Returns:
            A fully populated PoseStamped message in the 'map' frame.
        """
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = 0.0
        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = math.sin(theta / 2.0)
        pose.pose.orientation.w = math.cos(theta / 2.0)
        return pose

    def _execute_mission(self, plan: Dict[str, Any]) -> None:
        """Execute all waypoints in a mission plan sequentially.

        Iterates through each waypoint, converts it to a PoseStamped,
        and sends it to Nav2. Publishes progress after each waypoint.
        If a waypoint fails and retry_on_failure is enabled, retries once
        with reduced velocity. Handles cancellation at any point.

        Args:
            plan: Mission plan dict with keys 'mission_id' and 'waypoints'.
                  Each waypoint is a dict with 'x', 'y', 'theta' (floats).
        """
        mission_id: str = plan['mission_id']
        waypoints_raw: List[Dict[str, float]] = plan['waypoints']
        total_waypoints: int = len(waypoints_raw)

        self.get_logger().info(
            f'Starting mission {mission_id} with {total_waypoints} waypoint(s).'
        )
        self._publish_status(
            mission_id, 'IN_PROGRESS', 0, total_waypoints,
            'Mission execution started.'
        )

        poses: List[PoseStamped] = []
        for wp in waypoints_raw:
            x = float(wp.get('x', 0.0))
            y = float(wp.get('y', 0.0))
            theta = float(wp.get('theta', 0.0))
            poses.append(self._create_pose_stamped(x, y, theta))

        for idx, pose in enumerate(poses):
            if self._cancel_requested:
                self.get_logger().warn(
                    f'Mission {mission_id} cancelled before waypoint {idx + 1}.'
                )
                self._publish_status(
                    mission_id, 'CANCELLED', idx + 1, total_waypoints,
                    'Mission cancelled by user.'
                )
                break

            self.get_logger().info(
                f'Mission {mission_id}: Navigating to waypoint '
                f'{idx + 1}/{total_waypoints} '
                f'(x={poses[idx].pose.position.x:.2f}, '
                f'y={poses[idx].pose.position.y:.2f}).'
            )
            self._publish_status(
                mission_id, 'IN_PROGRESS', idx + 1, total_waypoints,
                f'Navigating to waypoint {idx + 1}.'
            )

            result = self._execute_waypoint(pose, self._goal_timeout)

            if result == TaskResult.SUCCEEDED:
                self.get_logger().info(
                    f'Mission {mission_id}: Waypoint {idx + 1} reached.'
                )
                self._publish_status(
                    mission_id, 'IN_PROGRESS', idx + 1, total_waypoints,
                    f'Waypoint {idx + 1} reached successfully.'
                )

            elif result == TaskResult.CANCELED:
                self.get_logger().warn(
                    f'Mission {mission_id}: Waypoint {idx + 1} was cancelled.'
                )
                self._publish_status(
                    mission_id, 'CANCELLED', idx + 1, total_waypoints,
                    f'Navigation to waypoint {idx + 1} was cancelled.'
                )
                break

            elif result == TaskResult.FAILED:
                self.get_logger().error(
                    f'Mission {mission_id}: Waypoint {idx + 1} failed.'
                )
                if self._retry_on_failure:
                    self.get_logger().info(
                        f'Retrying waypoint {idx + 1} with reduced velocity '
                        f'(factor={self._reduced_velocity_factor}).'
                    )
                    self._publish_status(
                        mission_id, 'RETRYING', idx + 1, total_waypoints,
                        f'Retrying waypoint {idx + 1} with reduced velocity.'
                    )
                    self._set_reduced_velocity()
                    retry_result = self._execute_waypoint(pose, self._goal_timeout)
                    self._restore_velocity()

                    if retry_result == TaskResult.SUCCEEDED:
                        self.get_logger().info(
                            f'Mission {mission_id}: Waypoint {idx + 1} '
                            f'reached on retry.'
                        )
                        self._publish_status(
                            mission_id, 'IN_PROGRESS', idx + 1, total_waypoints,
                            f'Waypoint {idx + 1} reached on retry.'
                        )
                    else:
                        self.get_logger().error(
                            f'Mission {mission_id}: Waypoint {idx + 1} '
                            f'failed on retry. Aborting mission.'
                        )
                        self._publish_status(
                            mission_id, 'FAILED', idx + 1, total_waypoints,
                            f'Waypoint {idx + 1} failed after retry. '
                            f'Mission aborted.'
                        )
                        break
                else:
                    self._publish_status(
                        mission_id, 'FAILED', idx + 1, total_waypoints,
                        f'Waypoint {idx + 1} failed. Retry disabled. '
                        f'Mission aborted.'
                    )
                    break
        else:
            # Loop completed without break — all waypoints succeeded
            self.get_logger().info(
                f'Mission {mission_id} completed successfully.'
            )
            self._publish_status(
                mission_id, 'COMPLETED', total_waypoints, total_waypoints,
                'All waypoints reached. Mission complete.'
            )

        # Mark mission as finished and try to start the next queued mission
        with self._mission_lock:
            self._current_mission_active = False

        self._start_execution_if_idle()

    def _execute_waypoint(self, pose: PoseStamped, timeout: float) -> TaskResult:
        """Send a single waypoint goal to Nav2 and wait for completion.

        Sends the pose via goToPose and polls isTaskComplete until the
        navigation finishes or the timeout expires. Checks for cancellation
        each iteration.

        Args:
            pose: The target PoseStamped to navigate to.
            timeout: Maximum time in seconds to wait for the waypoint.

        Returns:
            TaskResult indicating SUCCEEDED, FAILED, or CANCELED.
        """
        # Update the pose timestamp right before sending
        pose.header.stamp = self.get_clock().now().to_msg()
        self._navigator.goToPose(pose)

        start_time: float = time.monotonic()
        while not self._navigator.isTaskComplete():
            if self._cancel_requested:
                self._navigator.cancelTask()
                return TaskResult.CANCELED

            elapsed: float = time.monotonic() - start_time
            if elapsed > timeout:
                self.get_logger().warn(
                    f'Waypoint timed out after {timeout:.1f}s. Cancelling.'
                )
                self._navigator.cancelTask()
                # Wait briefly for cancellation to propagate
                time.sleep(0.5)
                return TaskResult.FAILED

            time.sleep(0.1)

        return self._navigator.getResult()

    def _publish_status(
        self,
        mission_id: str,
        status: str,
        current_wp: int,
        total_wps: int,
        message: str,
    ) -> None:
        """Publish execution status as a JSON message.

        Publishes a JSON-encoded status update on the /execution_status topic,
        containing mission progress information.

        Args:
            mission_id: Unique identifier for the mission.
            status: Current status string (e.g., 'IN_PROGRESS', 'COMPLETED').
            current_wp: Index of the current waypoint (1-based).
            total_wps: Total number of waypoints in the mission.
            message: Human-readable status message.
        """
        status_msg = String()
        status_data: Dict[str, Any] = {
            'mission_id': mission_id,
            'status': status,
            'current_waypoint': current_wp,
            'total_waypoints': total_wps,
            'message': message,
            'timestamp': self.get_clock().now().nanoseconds / 1e9,
        }
        status_msg.data = json.dumps(status_data)
        self._status_pub.publish(status_msg)
        self.get_logger().debug(f'Published status: {status_data}')

    def _cancel_all_missions(self) -> None:
        """Cancel the current navigation task and clear the mission queue.

        Sets the cancellation flag, calls Nav2's cancelTask, and empties
        the pending mission queue.
        """
        self._cancel_requested = True

        try:
            self._navigator.cancelTask()
            self.get_logger().info('Current Nav2 task cancelled.')
        except Exception as e:
            self.get_logger().warn(f'Error cancelling Nav2 task: {e}')

        with self._mission_lock:
            cleared_count: int = len(self._mission_queue)
            self._mission_queue.clear()

        self.get_logger().info(
            f'Mission queue cleared. {cleared_count} pending mission(s) removed.'
        )

    def _set_reduced_velocity(self) -> None:
        """Set Nav2 max velocity to a reduced value for retry attempts.

        Publishes a speed limit change through the Nav2 speed limit topic
        by setting the velocity scaling factor via the navigator's
        changeSpeedLimit method, using the configured reduced_velocity_factor.
        """
        try:
            speed_limit: float = self._reduced_velocity_factor
            self.get_logger().info(
                f'Setting velocity scaling factor to {speed_limit:.2f} for retry.'
            )
            # Use Nav2's speed limit interface
            # percentage=True means the value is treated as a fraction (0-1)
            self._navigator.changeSpeedLimit(speed_limit, percentage=True)
        except Exception as e:
            self.get_logger().warn(
                f'Could not set reduced velocity via Nav2 API: {e}. '
                f'Continuing with current velocity.'
            )

    def _restore_velocity(self) -> None:
        """Restore Nav2 velocity to full speed after a retry attempt.

        Resets the velocity scaling factor to 1.0 (100%).
        """
        try:
            self._navigator.changeSpeedLimit(1.0, percentage=True)
            self.get_logger().info('Velocity restored to 100%.')
        except Exception as e:
            self.get_logger().warn(
                f'Could not restore velocity via Nav2 API: {e}.'
            )


def main(args: Optional[List[str]] = None) -> None:
    """Entry point for the NavExecutorNode.

    Initializes ROS 2, creates the node, spins it, and handles
    graceful shutdown.

    Args:
        args: Command-line arguments passed to rclpy.init.
    """
    rclpy.init(args=args)
    node = NavExecutorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('NavExecutorNode interrupted by user.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
