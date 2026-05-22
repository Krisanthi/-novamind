"""LLM tool definitions for NovaMind structured output.

Defines Pydantic v2 models for every robot action and provides helper
functions to generate OpenAI / Groq-compatible tool definition lists and
to validate + parse incoming tool calls into standardised action plans.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ======================================================================
# Pydantic v2 Models
# ======================================================================


class Waypoint(BaseModel):
    """A 2-D pose on the map.

    Attributes:
        x: X-coordinate in metres (map frame).
        y: Y-coordinate in metres (map frame).
        theta: Heading in radians. Defaults to ``0.0``.
    """

    x: float = Field(..., description="X-coordinate in metres (map frame).")
    y: float = Field(..., description="Y-coordinate in metres (map frame).")
    theta: float = Field(
        default=0.0, description="Heading angle in radians. Defaults to 0.0."
    )


class NavigateToWaypoint(BaseModel):
    """Navigate the robot through an ordered list of waypoints.

    Attributes:
        waypoints: Ordered list of waypoints to visit.
        max_velocity: Maximum linear velocity in m/s.
        rationale: Natural-language explanation of why this action was chosen.
    """

    waypoints: List[Waypoint] = Field(
        ..., description="Ordered list of waypoints to visit."
    )
    max_velocity: float = Field(
        default=0.3, description="Maximum linear velocity in m/s."
    )
    rationale: str = Field(
        ..., description="Natural-language explanation of why this action was chosen."
    )


class PatrolArea(BaseModel):
    """Patrol a closed loop defined by at least three waypoints.

    Attributes:
        waypoints: At least three waypoints forming a patrol loop.
        patrol_count: Number of complete loops to execute.
        max_velocity: Maximum linear velocity in m/s.
        rationale: Natural-language explanation of why this action was chosen.
    """

    waypoints: List[Waypoint] = Field(
        ...,
        min_length=3,
        description="At least three waypoints forming a closed patrol loop.",
    )
    patrol_count: int = Field(
        default=1, description="Number of complete patrol loops to execute."
    )
    max_velocity: float = Field(
        default=0.2, description="Maximum linear velocity in m/s."
    )
    rationale: str = Field(
        ..., description="Natural-language explanation of why this action was chosen."
    )


class SearchForObject(BaseModel):
    """Search for a named object within a set of search-area waypoints.

    Attributes:
        target_object: Name or category of the object to find.
        search_area_waypoints: Waypoints defining the search area.
        max_velocity: Maximum linear velocity in m/s.
        rationale: Natural-language explanation of why this action was chosen.
    """

    target_object: str = Field(
        ..., description="Name or category of the object to find."
    )
    search_area_waypoints: List[Waypoint] = Field(
        ..., description="Waypoints defining the search area."
    )
    max_velocity: float = Field(
        default=0.2, description="Maximum linear velocity in m/s."
    )
    rationale: str = Field(
        ..., description="Natural-language explanation of why this action was chosen."
    )


class ReturnToDock(BaseModel):
    """Return the robot to its docking station.

    Attributes:
        dock_waypoint: The docking station pose. Defaults to (1, 1, 0).
        max_velocity: Maximum linear velocity in m/s.
        rationale: Natural-language explanation of why this action was chosen.
    """

    dock_waypoint: Waypoint = Field(
        default_factory=lambda: Waypoint(x=1.0, y=1.0, theta=0.0),
        description="The docking station pose. Defaults to (1.0, 1.0, 0.0).",
    )
    max_velocity: float = Field(
        default=0.3, description="Maximum linear velocity in m/s."
    )
    rationale: str = Field(
        ..., description="Natural-language explanation of why this action was chosen."
    )


class ReportStatus(BaseModel):
    """Request a status report from the robot.

    Attributes:
        report_type: The kind of report to generate (e.g. ``'full'``,
            ``'battery'``, ``'position'``).
        rationale: Natural-language explanation of why this action was chosen.
    """

    report_type: str = Field(
        default="full",
        description="The kind of report to generate (e.g. 'full', 'battery', 'position').",
    )
    rationale: str = Field(
        ..., description="Natural-language explanation of why this action was chosen."
    )


# ======================================================================
# Tool Definition Catalogue
# ======================================================================

_TOOL_DESCRIPTIONS: Dict[str, str] = {
    "navigate_to_waypoint": (
        "Navigate the robot through an ordered sequence of waypoints. "
        "Use this when the user asks the robot to go to one or more specific "
        "locations. Provide coordinates in the map frame (metres)."
    ),
    "patrol_area": (
        "Command the robot to patrol a closed area defined by at least three "
        "waypoints. The robot will traverse the loop a configurable number of "
        "times at the specified velocity."
    ),
    "search_for_object": (
        "Search for a named object within a bounded area. The robot will "
        "methodically visit the search-area waypoints while scanning for "
        "the target object using its perception stack."
    ),
    "return_to_dock": (
        "Return the robot to its docking / charging station. Use this when "
        "the user says 'come home', 'dock', 'return to base', or similar."
    ),
    "report_status": (
        "Generate and deliver a status report about the robot's current "
        "state (battery, position, active mission, etc.)."
    ),
}

_TOOL_MODEL_MAP: Dict[str, type] = {
    "navigate_to_waypoint": NavigateToWaypoint,
    "patrol_area": PatrolArea,
    "search_for_object": SearchForObject,
    "return_to_dock": ReturnToDock,
    "report_status": ReportStatus,
}

_PRIORITY_MAP: Dict[str, int] = {
    "return_to_dock": 1,
    "navigate_to_waypoint": 2,
    "patrol_area": 3,
    "search_for_object": 4,
    "report_status": 5,
}


def get_tool_definitions() -> List[Dict[str, Any]]:
    """Build an OpenAI / Groq-compatible list of tool definitions.

    Each entry has the shape::

        {
            "type": "function",
            "function": {
                "name": "<tool_name>",
                "description": "<human-readable description>",
                "parameters": { <JSON-Schema from Pydantic model> }
            }
        }

    Returns:
        A list of tool-definition dicts ready to be passed to the LLM API.
    """
    tools: List[Dict[str, Any]] = []
    for name, model_cls in _TOOL_MODEL_MAP.items():
        schema = model_cls.model_json_schema()
        # Strip Pydantic metadata keys that some providers choke on
        schema.pop("title", None)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": _TOOL_DESCRIPTIONS[name],
                    "parameters": schema,
                },
            }
        )
    return tools


# ======================================================================
# Tool-call Parsing / Validation
# ======================================================================


def _extract_waypoints(model_instance: Any) -> List[Dict[str, float]]:
    """Normalise waypoints from any model instance into a list of dicts.

    Args:
        model_instance: A validated Pydantic model that may contain
            ``waypoints``, ``search_area_waypoints``, or ``dock_waypoint``
            attributes.

    Returns:
        A list of ``{"x": …, "y": …, "theta": …}`` dicts.
    """
    if hasattr(model_instance, "waypoints"):
        return [wp.model_dump() for wp in model_instance.waypoints]
    if hasattr(model_instance, "search_area_waypoints"):
        return [wp.model_dump() for wp in model_instance.search_area_waypoints]
    if hasattr(model_instance, "dock_waypoint"):
        return [model_instance.dock_waypoint.model_dump()]
    return []


def parse_tool_call(tool_name: str, tool_args: dict) -> Dict[str, Any]:
    """Validate and convert a raw LLM tool call into a standardised action plan.

    The returned dict has a uniform schema regardless of the tool:

    * ``command_type`` – canonical tool name.
    * ``waypoints`` – list of waypoint dicts.
    * ``max_velocity`` – float m/s.
    * ``priority`` – integer (1 = highest).
    * ``rationale`` – string from the LLM.

    Additional keys are merged in for tool-specific fields (e.g.
    ``target_object`` for ``search_for_object``).

    Args:
        tool_name: The function name returned by the LLM (e.g.
            ``'navigate_to_waypoint'``).
        tool_args: The argument dict returned by the LLM.

    Returns:
        A standardised action-plan dict.

    Raises:
        ValueError: If ``tool_name`` is unknown.
        pydantic.ValidationError: If ``tool_args`` fail schema validation.
    """
    model_cls = _TOOL_MODEL_MAP.get(tool_name)
    if model_cls is None:
        raise ValueError(
            f"Unknown tool '{tool_name}'. "
            f"Valid tools: {list(_TOOL_MODEL_MAP.keys())}"
        )

    validated = model_cls.model_validate(tool_args)

    action_plan: Dict[str, Any] = {
        "command_type": tool_name,
        "waypoints": _extract_waypoints(validated),
        "max_velocity": getattr(validated, "max_velocity", 0.0),
        "priority": _PRIORITY_MAP.get(tool_name, 99),
        "rationale": validated.rationale,
    }

    # Merge tool-specific extras
    if tool_name == "patrol_area":
        action_plan["patrol_count"] = validated.patrol_count  # type: ignore[union-attr]
    elif tool_name == "search_for_object":
        action_plan["target_object"] = validated.target_object  # type: ignore[union-attr]
    elif tool_name == "report_status":
        action_plan["report_type"] = validated.report_type  # type: ignore[union-attr]

    logger.info("Parsed tool call '%s' → priority %d", tool_name, action_plan["priority"])
    return action_plan


# Module-level constant for direct import by other nodes
TOOL_SCHEMAS: List[Dict[str, Any]] = get_tool_definitions()
