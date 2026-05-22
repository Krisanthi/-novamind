"""LLM-powered reasoning engine for NovaMind voice commands.

This module provides the :class:`LLMReasoner` class, a standalone (non-ROS)
component that translates natural-language voice commands into structured robot
action plans by calling the Groq LLM API with tool-use.  When the LLM call
fails or returns unparseable output, the reasoner automatically retries with
exponential backoff and ultimately falls back to a deterministic rule-based
parser.

Typical usage::

    reasoner = LLMReasoner(groq_api_key="gsk_...")
    plan = await reasoner.parse_command("go to the conference room")
    print(plan)
    # {
    #     "mission_id": "...",
    #     "command_type": "navigate_to_waypoint",
    #     "waypoints": [{"x": 5.0, "y": 3.0, "z": 0.0}],
    #     "max_velocity": 0.3,
    #     "priority": "normal",
    #     "rationale": "User requested navigation to conference room.",
    # }
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List
from uuid import uuid4

import groq

from novamind.llm_tools import TOOL_SCHEMAS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_RETRIES: int = 3
"""Maximum number of retry attempts for transient Groq API failures."""

_INITIAL_BACKOFF_SECONDS: float = 1.0
"""Initial delay (in seconds) before the first retry.  Doubles each attempt."""

_LLM_MODEL: str = "llama-3.3-70b-versatile"
"""Groq model identifier used for command parsing."""


class LLMReasoner:
    """Parses natural-language commands into structured robot action plans.

    The reasoner first attempts to interpret a command via the Groq LLM API
    using structured tool-call output.  On transient failures it retries up
    to :data:`_MAX_RETRIES` times with exponential backoff, then falls back
    to a lightweight rule-based parser that handles common command patterns.

    Attributes:
        client: An instance of :class:`groq.AsyncGroq` used to call the API.
    """

    def __init__(self, groq_api_key: str) -> None:
        """Initialise the reasoner with a Groq API key.

        Args:
            groq_api_key: A valid Groq API key string.
        """
        self.client: groq.AsyncGroq = groq.AsyncGroq(api_key=groq_api_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def parse_command(self, command: str) -> Dict[str, Any]:
        """Parse a voice command into a structured action-plan dictionary.

        The method calls the Groq LLM with ``tool_choice='required'`` so the
        model is forced to emit a structured tool call.  The first tool call
        in the response is extracted and its JSON arguments are decoded into
        an action-plan dict.

        On any exception (API error, malformed JSON, missing fields) the
        method retries up to :data:`_MAX_RETRIES` times with exponential
        backoff.  If all retries are exhausted the deterministic
        :meth:`rule_based_fallback` is invoked instead.

        Args:
            command: The raw natural-language command string, e.g.
                ``"go to the conference room"``.

        Returns:
            A dict with the following keys:

            * ``mission_id`` – a unique UUID-4 string for this mission.
            * ``command_type`` – canonical action name (e.g.
              ``'navigate_to_waypoint'``).
            * ``waypoints`` – list of ``{"x": …, "y": …, "z": …}`` dicts.
            * ``max_velocity`` – maximum linear velocity in m/s.
            * ``priority`` – priority level string (e.g. ``'normal'``,
              ``'high'``).
            * ``rationale`` – human-readable explanation from the LLM.
        """
        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": self._build_system_prompt({}),
            },
            {
                "role": "user",
                "content": command,
            },
        ]

        delay: float = _INITIAL_BACKOFF_SECONDS

        for attempt in range(_MAX_RETRIES):
            try:
                response = await self.client.chat.completions.create(
                    model=_LLM_MODEL,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=1024,
                    tool_choice="required",
                    tools=TOOL_SCHEMAS,
                )

                tool_call = response.choices[0].message.tool_calls[0]
                function_name: str = tool_call.function.name
                arguments: Dict[str, Any] = json.loads(
                    tool_call.function.arguments,
                )

                action_plan: Dict[str, Any] = {
                    "mission_id": str(uuid4()),
                    "command_type": function_name,
                    "waypoints": arguments.get("waypoints", []),
                    "max_velocity": arguments.get("max_velocity", 0.3),
                    "priority": arguments.get("priority", "normal"),
                    "rationale": arguments.get("rationale", ""),
                }

                logger.info(
                    "LLM parsed command '%s' → %s (attempt %d)",
                    command,
                    function_name,
                    attempt + 1,
                )
                return action_plan

            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Groq API attempt %d/%d failed for command '%s': %s",
                    attempt + 1,
                    _MAX_RETRIES,
                    command,
                    exc,
                )
                await asyncio.sleep(delay)
                delay *= 2.0

        logger.warning(
            "All %d Groq retries exhausted for command '%s'; "
            "falling back to rule-based parser.",
            _MAX_RETRIES,
            command,
        )
        return self.rule_based_fallback(command)

    def rule_based_fallback(self, command: str) -> Dict[str, Any]:
        """Deterministic rule-based parser for common robot commands.

        This method is used as a last-resort fallback when the LLM API is
        unavailable or returns unparseable output.  It pattern-matches
        against well-known command templates and produces a valid
        action-plan dict.

        Supported patterns:

        * ``'go to …'`` / ``'navigate to …'`` → ``navigate_to_waypoint``
        * ``'patrol …'`` → ``patrol_area``
        * ``'return to dock'`` / ``'come back to charging station'`` →
          ``return_to_dock``
        * ``'stop'`` → ``cancel``

        Args:
            command: The raw natural-language command string.

        Returns:
            An action-plan dict with keys ``mission_id``,
            ``command_type``, ``waypoints``, ``max_velocity``,
            ``priority``, and ``rationale``.
        """
        lower: str = command.lower().strip()

        command_type: str
        waypoints: List[Dict[str, Any]]
        max_velocity: float
        priority: str
        rationale: str

        if "return to dock" in lower or "charging station" in lower:
            command_type = "return_to_dock"
            waypoints = [{"x": 0.0, "y": 0.0, "z": 0.0, "label": "dock"}]
            max_velocity = 0.3
            priority = "high"
            rationale = "Rule-based fallback: returning to dock."

        elif "stop" in lower:
            command_type = "cancel"
            waypoints = []
            max_velocity = 0.0
            priority = "critical"
            rationale = "Rule-based fallback: cancelling current mission."

        elif "patrol" in lower:
            command_type = "patrol_area"
            waypoints = [
                {"x": 0.0, "y": 0.0, "z": 0.0},
                {"x": 5.0, "y": 0.0, "z": 0.0},
                {"x": 5.0, "y": 5.0, "z": 0.0},
                {"x": 0.0, "y": 5.0, "z": 0.0},
            ]
            max_velocity = 0.25
            priority = "normal"
            rationale = "Rule-based fallback: patrolling default area."

        elif (
            lower.startswith("go to")
            or lower.startswith("navigate to")
            or "go to" in lower
            or "navigate to" in lower
        ):
            destination_label: str = _extract_destination(lower)
            waypoint: Dict[str, Any] = _KNOWN_LOCATIONS.get(
                destination_label,
                {"x": 1.0, "y": 1.0, "z": 0.0, "label": destination_label},
            )
            command_type = "navigate_to_waypoint"
            waypoints = [waypoint]
            max_velocity = 0.3
            priority = "normal"
            rationale = (
                f"Rule-based fallback: navigating to '{destination_label}'."
            )

        else:
            command_type = "navigate_to_waypoint"
            waypoints = [{"x": 0.0, "y": 0.0, "z": 0.0}]
            max_velocity = 0.3
            priority = "normal"
            rationale = (
                "Rule-based fallback: unrecognised command, defaulting to "
                "navigate_to_waypoint."
            )

        return {
            "mission_id": str(uuid4()),
            "command_type": command_type,
            "waypoints": waypoints,
            "max_velocity": max_velocity,
            "priority": priority,
            "rationale": rationale,
        }

    def _build_system_prompt(self, context: Dict[str, Any]) -> str:
        """Build the LLM system prompt, optionally enriched with context.

        The prompt instructs the model to act as a mobile-robot mission
        planner and embeds live telemetry so the LLM can make spatially
        aware decisions.

        Args:
            context: A dictionary that may contain:

                * ``robot_pose`` – ``{"x": …, "y": …, "z": …, "yaw": …}``
                * ``scene_context`` – free-text scene description.
                * ``recent_commands`` – list of recent command strings.
                * ``past_missions`` – list of ``{"mission_id": …,
                  "outcome": …}`` dicts.

        Returns:
            The fully-rendered system prompt string.
        """
        sections: List[str] = [
            "You are NovaMind, an autonomous mobile-robot mission planner.",
            "Translate the user's natural-language command into exactly one "
            "tool call.  Always provide waypoints in the map frame (metres) "
            "and a concise rationale.",
        ]

        robot_pose: Dict[str, Any] | None = context.get("robot_pose")
        if robot_pose is not None:
            sections.append(
                f"Current robot pose: "
                f"x={robot_pose.get('x', 0.0)}, "
                f"y={robot_pose.get('y', 0.0)}, "
                f"z={robot_pose.get('z', 0.0)}, "
                f"yaw={robot_pose.get('yaw', 0.0)}."
            )

        scene_context: str | None = context.get("scene_context")
        if scene_context is not None:
            sections.append(f"Scene context: {scene_context}")

        recent_commands: List[str] | None = context.get("recent_commands")
        if recent_commands is not None and len(recent_commands) > 0:
            history_str: str = ", ".join(
                f"'{cmd}'" for cmd in recent_commands
            )
            sections.append(
                f"Recent commands issued by the operator: {history_str}."
            )

        past_missions: List[Dict[str, Any]] | None = context.get(
            "past_missions",
        )
        if past_missions is not None and len(past_missions) > 0:
            mission_lines: List[str] = []
            for mission in past_missions:
                mid: str = mission.get("mission_id", "unknown")
                outcome: str = mission.get("outcome", "unknown")
                mission_lines.append(f"  - mission {mid}: {outcome}")
            missions_block: str = "\n".join(mission_lines)
            sections.append(
                f"Past mission outcomes:\n{missions_block}"
            )

        return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

_KNOWN_LOCATIONS: Dict[str, Dict[str, Any]] = {
    "conference_room": {"x": 5.0, "y": 3.0, "z": 0.0, "label": "conference_room"},
    "conference room": {"x": 5.0, "y": 3.0, "z": 0.0, "label": "conference_room"},
    "kitchen": {"x": 8.0, "y": 1.0, "z": 0.0, "label": "kitchen"},
    "lobby": {"x": 0.0, "y": 0.0, "z": 0.0, "label": "lobby"},
    "lab": {"x": 10.0, "y": 5.0, "z": 0.0, "label": "lab"},
    "dock": {"x": 0.0, "y": 0.0, "z": 0.0, "label": "dock"},
}


def _extract_destination(command: str) -> str:
    """Extract the destination name from a navigation command.

    Strips common prefixes like ``'go to the'``, ``'navigate to the'``,
    etc. and returns the remaining text as the destination label.

    Args:
        command: The lower-cased command string.

    Returns:
        A cleaned destination label string.
    """
    prefixes: List[str] = [
        "go to the ",
        "navigate to the ",
        "go to ",
        "navigate to ",
    ]
    for prefix in prefixes:
        idx: int = command.find(prefix)
        if idx != -1:
            return command[idx + len(prefix) :].strip()
    return command.strip()
