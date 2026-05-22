#!/usr/bin/env python3
"""ROS 2 Safety Validator Node for NovaMind.

Validates action plans against safety constraints before they are executed.
Checks include no-go zone avoidance (using Shapely polygons), velocity limits,
and map-bounds enforcement.

Copyright 2026 NovaMind Project. All rights reserved.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

try:
    from shapely.geometry import Point, Polygon
except ImportError:
    Point = None  # type: ignore[assignment,misc]
    Polygon = None  # type: ignore[assignment,misc]


class SafetyValidatorNode(Node):
    """ROS 2 node that validates action plans against safety constraints.

    Every incoming action plan from ``/action_plan`` is checked for no-go zone
    violations, velocity limits, and map-bounds compliance.  Approved plans are
    published on ``/validated_plan``; rejected plans produce a detailed reason
    on ``/safety_reject``.

    Attributes:
        _no_go_zones: List of dicts with 'name' and 'polygon' (Shapely Polygon).
        _max_velocity: Maximum allowed linear velocity (m/s).
        _max_angular_velocity: Maximum allowed angular velocity (rad/s).
        _min_obstacle_distance: Minimum required obstacle distance (m).
        _safety_margin: Buffer added around no-go zone polygons (m).
        _map_bounds: Tuple of (min_x, min_y, max_x, max_y) for the map.
    """

    def __init__(self) -> None:
        """Initialize the SafetyValidatorNode with parameters and topics."""
        super().__init__("safety_validator")

        # ── Validate critical dependencies ──────────────────────────────
        if yaml is None:
            self.get_logger().error(
                "PyYAML is not installed. Cannot load safety zones. "
                "Install with: pip install pyyaml"
            )
        if Polygon is None or Point is None:
            self.get_logger().error(
                "Shapely is not installed. Geometric safety checks disabled. "
                "Install with: pip install shapely"
            )

        # ── Declare parameters ──────────────────────────────────────────
        self.declare_parameter("safety_zones_file", "")
        self.declare_parameter("max_velocity", 0.5)
        self.declare_parameter("max_angular_velocity", 1.0)
        self.declare_parameter("min_obstacle_distance", 0.3)
        self.declare_parameter("safety_margin", 0.2)
        self.declare_parameter("map_min_x", -1.0)
        self.declare_parameter("map_min_y", -1.0)
        self.declare_parameter("map_max_x", 15.0)
        self.declare_parameter("map_max_y", 15.0)

        self._safety_zones_file: str = (
            self.get_parameter("safety_zones_file")
            .get_parameter_value()
            .string_value
        )
        self._max_velocity: float = (
            self.get_parameter("max_velocity")
            .get_parameter_value()
            .double_value
        )
        self._max_angular_velocity: float = (
            self.get_parameter("max_angular_velocity")
            .get_parameter_value()
            .double_value
        )
        self._min_obstacle_distance: float = (
            self.get_parameter("min_obstacle_distance")
            .get_parameter_value()
            .double_value
        )
        self._safety_margin: float = (
            self.get_parameter("safety_margin")
            .get_parameter_value()
            .double_value
        )

        map_min_x: float = (
            self.get_parameter("map_min_x").get_parameter_value().double_value
        )
        map_min_y: float = (
            self.get_parameter("map_min_y").get_parameter_value().double_value
        )
        map_max_x: float = (
            self.get_parameter("map_max_x").get_parameter_value().double_value
        )
        map_max_y: float = (
            self.get_parameter("map_max_y").get_parameter_value().double_value
        )
        self._map_bounds: Tuple[float, float, float, float] = (
            map_min_x,
            map_min_y,
            map_max_x,
            map_max_y,
        )

        # ── Load safety zones ──────────────────────────────────────────
        self._no_go_zones: List[Dict[str, Any]] = []
        if self._safety_zones_file:
            self._no_go_zones = self._load_safety_zones(self._safety_zones_file)
            self.get_logger().info(
                f"Loaded {len(self._no_go_zones)} no-go zone(s) from "
                f"'{self._safety_zones_file}'."
            )
        else:
            self.get_logger().warning(
                "No safety_zones_file specified. No-go zone checks disabled."
            )

        # ── Publishers ──────────────────────────────────────────────────
        self._pub_validated = self.create_publisher(
            String, "/validated_plan", 10
        )
        self._pub_reject = self.create_publisher(
            String, "/safety_reject", 10
        )

        # ── Subscriptions ───────────────────────────────────────────────
        self._sub_action_plan = self.create_subscription(
            String, "/action_plan", self._action_plan_callback, 10
        )

        self.get_logger().info(
            f"SafetyValidatorNode initialized — max_vel={self._max_velocity} m/s, "
            f"max_ang_vel={self._max_angular_velocity} rad/s, "
            f"safety_margin={self._safety_margin} m, "
            f"map_bounds={self._map_bounds}"
        )

    # ── Safety zone loading ─────────────────────────────────────────────

    def _load_safety_zones(self, file_path: str) -> List[Dict[str, Any]]:
        """Load no-go zone definitions from a YAML file.

        Expected YAML format::

            safety_zones:
              - name: "server_room_exclusion"
                polygon:
                  - [6.0, 5.0]
                  - [8.0, 5.0]
                  - [8.0, 7.0]
                  - [6.0, 7.0]
              - name: "stairwell"
                polygon:
                  - [2.0, 7.0]
                  - [3.0, 7.0]
                  - [3.0, 8.5]
                  - [2.0, 8.5]

        Args:
            file_path: Absolute or relative path to the YAML file.

        Returns:
            A list of dictionaries, each with ``name`` (str) and
            ``polygon`` (:class:`shapely.geometry.Polygon`) keys.
        """
        zones: List[Dict[str, Any]] = []

        if yaml is None:
            self.get_logger().error("Cannot load safety zones: PyYAML not installed.")
            return zones

        if Polygon is None:
            self.get_logger().error("Cannot load safety zones: Shapely not installed.")
            return zones

        path = Path(file_path)
        if not path.is_file():
            self.get_logger().error(
                f"Safety zones file not found: '{file_path}'"
            )
            return zones

        try:
            with open(path, "r", encoding="utf-8") as fh:
                data: Dict[str, Any] = yaml.safe_load(fh) or {}

            raw_zones: List[Dict[str, Any]] = data.get("safety_zones", [])
            for zone_def in raw_zones:
                name: str = zone_def.get("name", "unnamed_zone")
                vertices: List[List[float]] = zone_def.get("polygon", [])
                if len(vertices) < 3:
                    self.get_logger().warning(
                        f"Zone '{name}' has fewer than 3 vertices — skipping."
                    )
                    continue
                polygon = Polygon([(v[0], v[1]) for v in vertices])
                if not polygon.is_valid:
                    self.get_logger().warning(
                        f"Zone '{name}' has an invalid polygon geometry — skipping."
                    )
                    continue
                zones.append({"name": name, "polygon": polygon})
                self.get_logger().debug(
                    f"Loaded no-go zone '{name}' with {len(vertices)} vertices."
                )
        except yaml.YAMLError as exc:
            self.get_logger().error(f"YAML parsing error in '{file_path}': {exc}")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(
                f"Unexpected error loading safety zones: {exc}"
            )

        return zones

    # ── Geometric checks ────────────────────────────────────────────────

    def _is_in_no_go_zone(self, x: float, y: float) -> Tuple[bool, str]:
        """Check whether a point falls inside any buffered no-go zone.

        Args:
            x: X-coordinate of the point (metres).
            y: Y-coordinate of the point (metres).

        Returns:
            A tuple ``(violated, zone_name)``.  ``violated`` is True when the
            point lies inside a no-go zone (including the safety margin buffer).
            ``zone_name`` is the name of the first violated zone, or an empty
            string if none.
        """
        if Point is None or Polygon is None:
            self.get_logger().debug(
                "Shapely unavailable — skipping no-go zone check."
            )
            return False, ""

        point = Point(x, y)
        for zone in self._no_go_zones:
            buffered_polygon: Polygon = zone["polygon"].buffer(self._safety_margin)
            if point.within(buffered_polygon):
                return True, str(zone["name"])
        return False, ""

    def _validate_velocity(self, velocity: float) -> bool:
        """Check whether a velocity value is within the allowed limit.

        Args:
            velocity: The requested linear velocity in m/s.

        Returns:
            True if the velocity is at or below the maximum allowed.
        """
        return velocity <= self._max_velocity

    def _is_within_map_bounds(self, x: float, y: float) -> bool:
        """Check whether a point is within the configured map bounds.

        Args:
            x: X-coordinate of the point (metres).
            y: Y-coordinate of the point (metres).

        Returns:
            True if the point lies within the map boundary rectangle.
        """
        min_x, min_y, max_x, max_y = self._map_bounds
        return min_x <= x <= max_x and min_y <= y <= max_y

    # ── Full plan validation ────────────────────────────────────────────

    def _validate_plan(self, plan: Dict[str, Any]) -> Tuple[bool, str]:
        """Run all safety checks on an action plan.

        Validates:
            1. Velocity does not exceed the configured maximum.
            2. Every waypoint is within map bounds.
            3. No waypoint falls inside a buffered no-go zone.

        Args:
            plan: The parsed action plan dictionary.

        Returns:
            A tuple ``(is_valid, reason_json)``.  When ``is_valid`` is False,
            ``reason_json`` is a JSON-encoded string describing the violation.
        """
        mission_id: str = plan.get("mission_id", "unknown")

        # ── Velocity check ──────────────────────────────────────────────
        max_vel: float = float(plan.get("max_velocity", 0.0))
        if not self._validate_velocity(max_vel):
            rejection = {
                "mission_id": mission_id,
                "rejection_reason": (
                    f"Requested velocity {max_vel:.2f} m/s exceeds limit of "
                    f"{self._max_velocity:.2f} m/s."
                ),
                "violated_zone": "",
                "violating_waypoint": None,
            }
            return False, json.dumps(rejection)

        # ── Waypoint checks ─────────────────────────────────────────────
        waypoints: List[Dict[str, float]] = plan.get("waypoints", [])
        for idx, wp in enumerate(waypoints):
            wx: float = float(wp.get("x", 0.0))
            wy: float = float(wp.get("y", 0.0))

            # Map bounds
            if not self._is_within_map_bounds(wx, wy):
                rejection = {
                    "mission_id": mission_id,
                    "rejection_reason": (
                        f"Waypoint {idx} ({wx:.2f}, {wy:.2f}) is outside map bounds "
                        f"{self._map_bounds}."
                    ),
                    "violated_zone": "map_boundary",
                    "violating_waypoint": {"index": idx, "x": wx, "y": wy},
                }
                return False, json.dumps(rejection)

            # No-go zone
            in_zone, zone_name = self._is_in_no_go_zone(wx, wy)
            if in_zone:
                rejection = {
                    "mission_id": mission_id,
                    "rejection_reason": (
                        f"Waypoint {idx} ({wx:.2f}, {wy:.2f}) violates no-go zone "
                        f"'{zone_name}' (including {self._safety_margin}m safety margin)."
                    ),
                    "violated_zone": zone_name,
                    "violating_waypoint": {"index": idx, "x": wx, "y": wy},
                }
                return False, json.dumps(rejection)

        return True, ""

    # ── Topic callback ──────────────────────────────────────────────────

    def _action_plan_callback(self, msg: String) -> None:
        """Validate an incoming action plan and route it accordingly.

        Approved plans are published on ``/validated_plan``.  Rejected plans
        produce a detailed reason on ``/safety_reject``.

        Args:
            msg: Incoming ``std_msgs/String`` with a JSON-encoded action plan.
        """
        # ── Parse JSON ──────────────────────────────────────────────────
        try:
            plan: Dict[str, Any] = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().error(
                f"Malformed action plan JSON — rejecting: {exc}"
            )
            reject_msg = String()
            reject_msg.data = json.dumps(
                {
                    "mission_id": "unknown",
                    "rejection_reason": f"Malformed JSON: {exc}",
                    "violated_zone": "",
                    "violating_waypoint": None,
                }
            )
            self._pub_reject.publish(reject_msg)
            return

        mission_id: str = plan.get("mission_id", "unknown")
        command_type: str = plan.get("command_type", "unknown")

        self.get_logger().info(
            f"Validating plan: mission_id={mission_id}, "
            f"command_type={command_type}, "
            f"waypoints={len(plan.get('waypoints', []))}"
        )

        # ── Run validation ──────────────────────────────────────────────
        is_valid, rejection_json = self._validate_plan(plan)

        if is_valid:
            approved_msg = String()
            approved_msg.data = msg.data  # forward the original plan
            self._pub_validated.publish(approved_msg)
            self.get_logger().info(
                f"APPROVED: mission_id={mission_id}, "
                f"command_type={command_type}"
            )
        else:
            reject_msg = String()
            reject_msg.data = rejection_json
            self._pub_reject.publish(reject_msg)
            self.get_logger().warning(
                f"REJECTED: mission_id={mission_id} — "
                f"{json.loads(rejection_json).get('rejection_reason', 'unknown')}"
            )


def main(args: list[str] | None = None) -> None:
    """Entry point for the safety_validator node.

    Args:
        args: Command-line arguments forwarded to ``rclpy.init``.
    """
    rclpy.init(args=args)
    node = SafetyValidatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt received — shutting down.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
