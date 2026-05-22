#!/usr/bin/env python3
"""Standalone safety validator for NovaMind robot action plans.

Validates action plans against no-go zone constraints, velocity limits,
and safety margins before execution.  This module is intentionally free
of ROS 2 dependencies so it can be imported and tested independently.

Copyright 2026 NovaMind Project. All rights reserved.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml
from shapely.geometry import Point, Polygon

logger: logging.Logger = logging.getLogger(__name__)


class SafetyValidator:
    """Validates robot action plans against spatial and kinematic safety rules.

    The validator checks every proposed plan for:

    * **No-go zone violations** — waypoints must not lie inside any restricted
      polygon (including a configurable safety-margin buffer).
    * **Velocity limits** — the requested ``max_velocity`` must not exceed
      the configured ceiling.
    * **Structural validity** — the plan must contain a non-empty list of
      waypoints.

    Attributes:
        zones: List of no-go zone dicts, each with ``name`` (str) and
            ``polygon`` (:class:`shapely.geometry.Polygon`) keys.
        safety_margin: Buffer distance (metres) added around every no-go
            zone polygon when checking proximity.
        max_allowed_velocity: Maximum permitted linear velocity (m/s).
    """

    def __init__(
        self,
        *,
        zones: List[Dict[str, Any]] | None = None,
        safety_margin: float = 0.2,
        max_allowed_velocity: float = 0.5,
    ) -> None:
        """Initialize the SafetyValidator.

        Args:
            zones: Optional pre-loaded list of no-go zone definitions.
                Each dict must contain ``name`` (str) and ``polygon``
                (:class:`shapely.geometry.Polygon`).  Defaults to an
                empty list.
            safety_margin: Buffer distance in metres added around each
                no-go zone polygon for proximity checks.
            max_allowed_velocity: Maximum allowed linear velocity in m/s.
        """
        self.zones: List[Dict[str, Any]] = zones if zones is not None else []
        self.safety_margin: float = safety_margin
        self.max_allowed_velocity: float = max_allowed_velocity

    # ── Public API ──────────────────────────────────────────────────────

    def validate_plan(self, plan: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate an action plan against all safety constraints.

        The method performs checks in the following order:

        1. Structural validation — ``waypoints`` key must be present and
           contain a non-empty list.
        2. Velocity check — ``max_velocity`` must not exceed
           ``self.max_allowed_velocity``.
        3. Spatial checks — each waypoint must be outside every no-go zone
           (including the safety-margin buffer).

        Args:
            plan: An action-plan dictionary.  Expected keys include
                ``waypoints`` (list of dicts with ``x`` and ``y`` floats),
                ``max_velocity`` (float), and optionally ``mission_id``,
                ``command_type``, ``priority``, and ``rationale``.

        Returns:
            A ``(is_valid, reason)`` tuple.  When ``is_valid`` is True the
            ``reason`` string is empty.  When False the ``reason`` describes
            the first detected violation.
        """
        # ── Structural validation ───────────────────────────────────────
        if "waypoints" not in plan:
            reason = "Invalid plan: missing waypoints field"
            logger.warning(reason)
            return False, reason

        waypoints: Any = plan["waypoints"]
        if not isinstance(waypoints, list):
            reason = "Invalid plan: waypoints field is not a list"
            logger.warning(reason)
            return False, reason

        if len(waypoints) == 0:
            reason = (
                "Empty waypoints list — no actionable waypoints provided"
            )
            logger.warning(reason)
            return False, reason

        # ── Velocity check ──────────────────────────────────────────────
        max_vel: float = float(plan.get("max_velocity", 0.0))
        if max_vel > self.max_allowed_velocity:
            reason = (
                f"Velocity limit exceeded: {max_vel} m/s exceeds "
                f"maximum allowed {self.max_allowed_velocity} m/s"
            )
            logger.warning(reason)
            return False, reason

        # ── Spatial / no-go zone checks ─────────────────────────────────
        for idx, wp in enumerate(waypoints):
            wx: float = float(wp.get("x", 0.0))
            wy: float = float(wp.get("y", 0.0))
            point = Point(wx, wy)

            for zone in self.zones:
                zone_name: str = zone["name"]
                polygon: Polygon = zone["polygon"]

                # Direct containment check.
                if point.within(polygon):
                    reason = (
                        f"Waypoint {idx} ({wx}, {wy}) is inside no-go "
                        f"zone '{zone_name}'"
                    )
                    logger.warning(reason)
                    return False, reason

                # Safety-margin proximity check.
                distance_to_boundary: float = point.distance(polygon.exterior)
                if distance_to_boundary < self.safety_margin:
                    reason = (
                        f"Waypoint {idx} ({wx}, {wy}) is within the "
                        f"safety margin ({self.safety_margin} m) of no-go "
                        f"zone '{zone_name}' — distance to boundary: "
                        f"{distance_to_boundary:.4f} m"
                    )
                    logger.warning(reason)
                    return False, reason

        return True, ""

    def load_zones_from_yaml(self, yaml_path: str) -> List[Dict[str, Any]]:
        """Load no-go zone definitions from a YAML configuration file.

        Expected YAML structure::

            no_go_zones:
              - name: "server_room"
                polygon:
                  - [1.0, 1.0]
                  - [1.0, 3.0]
                  - [3.0, 3.0]
                  - [3.0, 1.0]
              - name: "electrical_closet"
                polygon:
                  - [5.0, 5.0]
                  - [5.0, 6.0]
                  - [6.0, 6.0]
                  - [6.0, 5.0]

        Each polygon entry is converted to a
        :class:`shapely.geometry.Polygon` instance.  Zones with fewer than
        three vertices or invalid geometry are logged as warnings and
        skipped.

        Args:
            yaml_path: Absolute or relative path to the YAML file
                containing zone definitions.

        Returns:
            A list of zone dictionaries, each with ``name`` (str) and
            ``polygon`` (:class:`shapely.geometry.Polygon`) keys.

        Raises:
            FileNotFoundError: If *yaml_path* does not point to an
                existing file.
            yaml.YAMLError: If the file cannot be parsed as valid YAML.
        """
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Safety zones file not found: '{yaml_path}'"
            )

        with open(path, "r", encoding="utf-8") as fh:
            data: Dict[str, Any] = yaml.safe_load(fh) or {}

        raw_zones: List[Dict[str, Any]] = data.get("no_go_zones", [])
        loaded_zones: List[Dict[str, Any]] = []

        for zone_def in raw_zones:
            name: str = zone_def.get("name", "unnamed_zone")
            vertices: List[List[float]] = zone_def.get("polygon", [])

            if len(vertices) < 3:
                logger.warning(
                    "Zone '%s' has fewer than 3 vertices — skipping.", name
                )
                continue

            polygon = Polygon([(v[0], v[1]) for v in vertices])
            if not polygon.is_valid:
                logger.warning(
                    "Zone '%s' has invalid polygon geometry — skipping.", name
                )
                continue

            loaded_zones.append({"name": name, "polygon": polygon})
            logger.debug(
                "Loaded no-go zone '%s' with %d vertices.", name, len(vertices)
            )

        self.zones = loaded_zones
        logger.info("Loaded %d no-go zone(s) from '%s'.", len(loaded_zones), yaml_path)
        return loaded_zones
