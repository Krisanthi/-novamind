"""Tests for the NovaMind safety validator module.

This module tests the SafetyValidator class responsible for validating
robot action plans against no-go zone constraints, velocity limits,
and safety margins before execution.
"""

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pytest
import yaml
from shapely.geometry import Point, Polygon
from unittest.mock import MagicMock, patch

from novamind.safety_validator import SafetyValidator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_zones() -> list[dict[str, Any]]:
    """Provide a list of sample no-go zone definitions.

    Returns:
        A list of zone dicts, each containing a 'name' string and a
        'polygon' shapely Polygon object.
    """
    return [
        {
            "name": "server_room",
            "polygon": Polygon([
                (1.0, 1.0),
                (1.0, 3.0),
                (3.0, 3.0),
                (3.0, 1.0),
            ]),
        },
        {
            "name": "electrical_closet",
            "polygon": Polygon([
                (5.0, 5.0),
                (5.0, 6.0),
                (6.0, 6.0),
                (6.0, 5.0),
            ]),
        },
    ]


@pytest.fixture
def validator(sample_zones: list[dict[str, Any]]) -> SafetyValidator:
    """Create a SafetyValidator with pre-loaded sample zones.

    Args:
        sample_zones: The sample zone definitions fixture.

    Returns:
        A configured SafetyValidator ready for testing.
    """
    with patch.object(SafetyValidator, "__init__", lambda self, **kw: None):
        v = SafetyValidator.__new__(SafetyValidator)
        v.zones = sample_zones
        v.safety_margin = 0.1
        v.max_allowed_velocity = 0.5
        return v


def _make_plan(
    waypoints: list[dict[str, float]],
    max_velocity: float = 0.3,
    command_type: str = "navigate_to_waypoint",
    priority: str = "normal",
) -> dict[str, Any]:
    """Build a minimal action plan dict for testing.

    Args:
        waypoints: List of waypoint dicts with x, y, z keys.
        max_velocity: Maximum velocity in m/s.
        command_type: The command type string.
        priority: Priority level string.

    Returns:
        A fully-populated action plan dict.
    """
    return {
        "mission_id": str(uuid.uuid4()),
        "command_type": command_type,
        "waypoints": waypoints,
        "max_velocity": max_velocity,
        "priority": priority,
        "rationale": "Test plan.",
    }


# ---------------------------------------------------------------------------
# Tests — No-Go Zones
# ---------------------------------------------------------------------------


def test_waypoint_in_no_go_zone(validator: SafetyValidator) -> None:
    """Verify that a waypoint inside a no-go polygon is rejected.

    A waypoint at (2.0, 2.0) lies inside the server_room polygon
    defined by [(1,1), (1,3), (3,3), (3,1)].  The validator must
    reject the plan and include the zone name in the reason.
    """
    plan = _make_plan(waypoints=[{"x": 2.0, "y": 2.0, "z": 0.0}])

    is_valid, reason = validator.validate_plan(plan)

    assert is_valid is False
    assert "server_room" in reason.lower()


def test_waypoint_outside_no_go_zone(validator: SafetyValidator) -> None:
    """Verify that waypoints far from all no-go zones are approved.

    Points at (10, 10) and (12, 12) are well outside every defined zone.
    """
    plan = _make_plan(
        waypoints=[
            {"x": 10.0, "y": 10.0, "z": 0.0},
            {"x": 12.0, "y": 12.0, "z": 0.0},
        ],
    )

    is_valid, reason = validator.validate_plan(plan)

    assert is_valid is True
    assert reason == ""


def test_waypoint_near_no_go_zone_with_margin(
    validator: SafetyValidator,
) -> None:
    """Verify rejection when a waypoint is within the safety margin.

    Point (3.05, 2.0) is just outside the server_room polygon boundary
    but within the 0.1 m safety margin.
    """
    plan = _make_plan(waypoints=[{"x": 3.05, "y": 2.0, "z": 0.0}])

    is_valid, reason = validator.validate_plan(plan)

    assert is_valid is False
    assert "server_room" in reason.lower() or "margin" in reason.lower()


def test_multiple_waypoints_one_invalid(
    validator: SafetyValidator,
) -> None:
    """Verify rejection identifies the violating waypoint index.

    The first waypoint (10, 10) is safe; the second (2, 2) falls inside
    the server_room zone.  The reason must reference waypoint index 1.
    """
    plan = _make_plan(
        waypoints=[
            {"x": 10.0, "y": 10.0, "z": 0.0},
            {"x": 2.0, "y": 2.0, "z": 0.0},
        ],
    )

    is_valid, reason = validator.validate_plan(plan)

    assert is_valid is False
    assert "1" in reason or "second" in reason.lower()


# ---------------------------------------------------------------------------
# Tests — Velocity Limits
# ---------------------------------------------------------------------------


def test_velocity_limit_exceeded(validator: SafetyValidator) -> None:
    """Verify rejection when max_velocity exceeds the allowed limit.

    A max_velocity of 1.0 m/s is above the 0.5 m/s threshold.
    """
    plan = _make_plan(
        waypoints=[{"x": 10.0, "y": 10.0, "z": 0.0}],
        max_velocity=1.0,
    )

    is_valid, reason = validator.validate_plan(plan)

    assert is_valid is False
    assert "velocity" in reason.lower()


def test_velocity_within_limit(validator: SafetyValidator) -> None:
    """Verify approval when max_velocity is within the allowed limit.

    A max_velocity of 0.3 m/s is safely below the 0.5 m/s threshold.
    """
    plan = _make_plan(
        waypoints=[{"x": 10.0, "y": 10.0, "z": 0.0}],
        max_velocity=0.3,
    )

    is_valid, reason = validator.validate_plan(plan)

    assert is_valid is True
    assert reason == ""


# ---------------------------------------------------------------------------
# Tests — Edge Cases
# ---------------------------------------------------------------------------


def test_malformed_plan_json(validator: SafetyValidator) -> None:
    """Verify graceful handling of a malformed / incomplete plan.

    Passing a plan missing required fields (e.g. no 'waypoints' key)
    should result in rejection with a descriptive parse-error reason.
    """
    malformed_plan: dict[str, Any] = {
        "mission_id": str(uuid.uuid4()),
        "command_type": "navigate_to_waypoint",
        # 'waypoints' deliberately missing
        "max_velocity": 0.3,
    }

    is_valid, reason = validator.validate_plan(malformed_plan)

    assert is_valid is False
    assert "error" in reason.lower() or "missing" in reason.lower() or "invalid" in reason.lower()


def test_empty_waypoints(validator: SafetyValidator) -> None:
    """Verify rejection when the waypoints list is empty.

    An action plan with zero waypoints is not actionable and must be
    rejected with an appropriate reason.
    """
    plan = _make_plan(waypoints=[])

    is_valid, reason = validator.validate_plan(plan)

    assert is_valid is False
    assert "empty" in reason.lower() or "waypoint" in reason.lower()


# ---------------------------------------------------------------------------
# Tests — YAML Zone Loading
# ---------------------------------------------------------------------------


def test_zone_loading_from_yaml(tmp_path: Path) -> None:
    """Verify zones are correctly loaded from a YAML configuration file.

    Creates a temporary YAML with two zone definitions, loads them via
    load_zones_from_yaml, and asserts that the resulting shapely Polygons
    have the expected coordinates.
    """
    yaml_content: dict[str, Any] = {
        "no_go_zones": [
            {
                "name": "server_room",
                "polygon": [
                    [1.0, 1.0],
                    [1.0, 3.0],
                    [3.0, 3.0],
                    [3.0, 1.0],
                ],
            },
            {
                "name": "electrical_closet",
                "polygon": [
                    [5.0, 5.0],
                    [5.0, 6.0],
                    [6.0, 6.0],
                    [6.0, 5.0],
                ],
            },
        ]
    }

    yaml_path = tmp_path / "safety_zones.yaml"
    yaml_path.write_text(yaml.dump(yaml_content, default_flow_style=False))

    with patch.object(SafetyValidator, "__init__", lambda self, **kw: None):
        v = SafetyValidator.__new__(SafetyValidator)
        v.zones = []
        v.safety_margin = 0.1
        v.max_allowed_velocity = 0.5

    loaded_zones = v.load_zones_from_yaml(str(yaml_path))

    assert len(loaded_zones) == 2

    server_zone = next(z for z in loaded_zones if z["name"] == "server_room")
    assert isinstance(server_zone["polygon"], Polygon)
    assert server_zone["polygon"].contains(Point(2.0, 2.0))
    assert not server_zone["polygon"].contains(Point(10.0, 10.0))

    closet_zone = next(z for z in loaded_zones if z["name"] == "electrical_closet")
    assert isinstance(closet_zone["polygon"], Polygon)
    assert closet_zone["polygon"].contains(Point(5.5, 5.5))
