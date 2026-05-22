#!/usr/bin/env python3
"""ROS 2 LLM Reasoning Node for NovaMind.

Subscribes to voice commands, robot state, and scene context.  Constructs a
rich contextual prompt and calls the Groq API (LLaMA 3.3 70B) to generate
structured action plans for the Unitree Go2 quadruped robot.  Falls back to
rule-based parsing on API failure.

Copyright 2026 NovaMind Project. All rights reserved.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

try:
    from groq import Groq
except ImportError:
    Groq = None  # type: ignore[assignment,misc]

# Project-local imports — graceful fallback so the node can at least start.
try:
    from novamind.memory_manager import MemoryManager  # type: ignore[import-untyped]
except ImportError:
    MemoryManager = None  # type: ignore[assignment,misc]

try:
    from novamind.llm_tools import TOOL_SCHEMAS  # type: ignore[import-untyped]
except ImportError:
    TOOL_SCHEMAS: list[dict[str, Any]] = []  # type: ignore[no-redef]

# ── Constants ───────────────────────────────────────────────────────────────

_SYSTEM_PROMPT_TEMPLATE: str = """\
You are NovaMind, an intelligent navigation assistant for the Unitree Go2 quadruped robot.

Current Robot State:
- Position: ({x:.2f}, {y:.2f}), Heading: {theta:.2f} rad
- Battery: {battery}%
- Current Mission: {mission_status}

Detected Objects in Scene:
{scene_objects}

Recent Command History:
{recent_commands}

Relevant Past Missions:
{past_missions}

Known Locations:
- charging_dock: (1.0, 1.0)
- main_office: (3.0, 4.0)
- conference_room: (7.0, 2.0)
- server_room: (7.0, 6.0)
- entrance: (0.0, 0.0)

Instructions:
Analyze the user's voice command and select the appropriate tool to execute.
Consider the robot's current position, battery level, and nearby obstacles.
If the command is ambiguous, use past mission context to infer intent.
Always prioritize safety - avoid no-go zones and maintain safe velocities.
"""

_KNOWN_LOCATIONS: Dict[str, Tuple[float, float]] = {
    "charging_dock": (1.0, 1.0),
    "charging dock": (1.0, 1.0),
    "dock": (1.0, 1.0),
    "main_office": (3.0, 4.0),
    "main office": (3.0, 4.0),
    "office": (3.0, 4.0),
    "conference_room": (7.0, 2.0),
    "conference room": (7.0, 2.0),
    "conference": (7.0, 2.0),
    "server_room": (7.0, 6.0),
    "server room": (7.0, 6.0),
    "server": (7.0, 6.0),
    "entrance": (0.0, 0.0),
    "home": (0.0, 0.0),
}


class LLMReasoningNode(Node):
    """ROS 2 node that translates voice commands into structured action plans.

    Uses the Groq API with LLaMA 3.3 70B to reason about user commands in
    the context of the robot's current state, scene perception, and mission
    history.  On API failure, falls back to deterministic rule-based parsing.

    Attributes:
        _groq_client: Groq API client instance.
        _memory_manager: MemoryManager for Redis/FAISS/SQLite storage.
        _latest_robot_state: Most recent robot state dictionary.
        _latest_scene_context: Most recent scene description string.
    """

    def __init__(self) -> None:
        """Initialize the LLMReasoningNode with parameters, topics, and clients."""
        super().__init__("llm_reasoning")

        # ── Declare parameters ──────────────────────────────────────────
        self.declare_parameter(
            "groq_api_key", os.environ.get("GROQ_API_KEY", "")
        )
        self.declare_parameter("model_name", "llama-3.3-70b-versatile")
        self.declare_parameter("temperature", 0.1)
        self.declare_parameter("max_retries", 3)
        self.declare_parameter("retry_base_delay", 1.0)
        self.declare_parameter("max_tokens", 1024)

        self._groq_api_key: str = (
            self.get_parameter("groq_api_key").get_parameter_value().string_value
        )
        self._model_name: str = (
            self.get_parameter("model_name").get_parameter_value().string_value
        )
        self._temperature: float = (
            self.get_parameter("temperature").get_parameter_value().double_value
        )
        self._max_retries: int = (
            self.get_parameter("max_retries").get_parameter_value().integer_value
        )
        self._retry_base_delay: float = (
            self.get_parameter("retry_base_delay").get_parameter_value().double_value
        )
        self._max_tokens: int = (
            self.get_parameter("max_tokens").get_parameter_value().integer_value
        )

        # ── Groq client ────────────────────────────────────────────────
        self._groq_client: Optional[Groq] = None  # type: ignore[assignment]
        if Groq is None:
            self.get_logger().error(
                "groq package not installed. LLM reasoning is disabled. "
                "Install with: pip install groq"
            )
        elif not self._groq_api_key:
            self.get_logger().error(
                "GROQ_API_KEY is not set. Provide via parameter or environment "
                "variable. LLM reasoning will fall back to rule-based parsing."
            )
        else:
            self._groq_client = Groq(api_key=self._groq_api_key)
            self.get_logger().info("Groq API client initialised.")

        # ── Memory manager ──────────────────────────────────────────────
        self._memory_manager: Optional[MemoryManager] = None  # type: ignore[assignment]
        if MemoryManager is not None:
            try:
                self._memory_manager = MemoryManager()
                self.get_logger().info("MemoryManager initialised.")
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(
                    f"MemoryManager initialisation failed: {exc}. "
                    "Continuing without persistent memory."
                )
        else:
            self.get_logger().warning(
                "MemoryManager module not found. Memory features disabled."
            )

        # ── Robot state / scene tracking ────────────────────────────────
        self._latest_robot_state: Dict[str, Any] = {
            "x": 0.0,
            "y": 0.0,
            "theta": 0.0,
            "battery": 100,
            "mission_status": "idle",
        }
        self._latest_scene_context: str = "No objects detected."

        # ── Publishers ──────────────────────────────────────────────────
        self._pub_action_plan = self.create_publisher(
            String, "/action_plan", 10
        )

        # ── Subscriptions ───────────────────────────────────────────────
        self._sub_voice = self.create_subscription(
            String, "/voice_command", self._voice_command_callback, 10
        )
        self._sub_robot_state = self.create_subscription(
            String, "/robot_state", self._robot_state_callback, 10
        )
        self._sub_scene = self.create_subscription(
            String, "/scene_context", self._scene_context_callback, 10
        )

        self.get_logger().info(
            f"LLMReasoningNode initialized — model={self._model_name}, "
            f"temperature={self._temperature}, max_retries={self._max_retries}"
        )

    # ── State-tracking callbacks ────────────────────────────────────────

    def _robot_state_callback(self, msg: String) -> None:
        """Update the cached robot state from a /robot_state message.

        Expects JSON with keys: x, y, theta, battery, mission_status.

        Args:
            msg: Incoming ``std_msgs/String`` message with JSON payload.
        """
        try:
            state: Dict[str, Any] = json.loads(msg.data)
            self._latest_robot_state.update(state)
            self.get_logger().debug(
                f"Robot state updated: x={state.get('x')}, y={state.get('y')}"
            )
        except json.JSONDecodeError as exc:
            self.get_logger().warning(f"Malformed robot_state JSON: {exc}")

    def _scene_context_callback(self, msg: String) -> None:
        """Update the cached scene context from a /scene_context message.

        Args:
            msg: Incoming ``std_msgs/String`` message with scene description.
        """
        self._latest_scene_context = msg.data.strip() or "No objects detected."
        self.get_logger().debug(
            f"Scene context updated ({len(self._latest_scene_context)} chars)."
        )

    # ── Voice command processing ────────────────────────────────────────

    def _voice_command_callback(self, msg: String) -> None:
        """Process an incoming voice command through the LLM pipeline.

        Steps:
            1. Gather current robot state and scene context.
            2. Retrieve recent command history and similar past missions.
            3. Build the system prompt with full contextual injection.
            4. Call Groq API with exponential backoff.
            5. Parse tool-call response into an action plan.
            6. Log the interaction to persistent storage.
            7. Publish the action plan on /action_plan.

        Falls back to rule-based parsing if the API is unavailable or all
        retries are exhausted.

        Args:
            msg: Incoming ``std_msgs/String`` with the transcribed command.
        """
        command: str = msg.data.strip()
        if not command:
            self.get_logger().debug("Empty voice command received — ignoring.")
            return

        self.get_logger().info(f"Processing voice command: '{command}'")

        # ── 1. Gather context ───────────────────────────────────────────
        rs = self._latest_robot_state
        scene_objects: str = self._latest_scene_context

        recent_commands: str = self._get_recent_commands(n=3)
        past_missions: str = self._get_similar_missions(command, top_k=3)

        # ── 2. Build system prompt ──────────────────────────────────────
        system_prompt: str = _SYSTEM_PROMPT_TEMPLATE.format(
            x=float(rs.get("x", 0.0)),
            y=float(rs.get("y", 0.0)),
            theta=float(rs.get("theta", 0.0)),
            battery=int(rs.get("battery", 100)),
            mission_status=str(rs.get("mission_status", "idle")),
            scene_objects=scene_objects,
            recent_commands=recent_commands,
            past_missions=past_missions,
        )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": command},
        ]

        # ── 3. Call LLM with retry ──────────────────────────────────────
        action_plan: Optional[Dict[str, Any]] = None
        llm_response_raw: str = ""

        if self._groq_client is not None and TOOL_SCHEMAS:
            action_plan, llm_response_raw = self._call_groq_with_retry(messages)

        if action_plan is None:
            self.get_logger().warning(
                "LLM call failed or unavailable — falling back to rule-based parsing."
            )
            action_plan = self._rule_based_parse(command)
            llm_response_raw = json.dumps(action_plan, indent=2)

        # ── 4. Log to persistent storage ────────────────────────────────
        self._log_interaction(
            command=command,
            system_prompt=system_prompt,
            llm_response=llm_response_raw,
            action_plan=action_plan,
        )

        # ── 5. Publish action plan ──────────────────────────────────────
        plan_msg = String()
        plan_msg.data = json.dumps(action_plan)
        self._pub_action_plan.publish(plan_msg)
        self.get_logger().info(
            f"Published action plan: mission_id={action_plan.get('mission_id')}, "
            f"command_type={action_plan.get('command_type')}"
        )

    # ── Groq API call with retry ────────────────────────────────────────

    def _call_groq_with_retry(
        self, messages: List[Dict[str, str]]
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Call the Groq API with exponential backoff retry.

        Args:
            messages: Chat messages list with system and user entries.

        Returns:
            A tuple of (action_plan_dict, raw_response_string).
            action_plan_dict is None if all retries failed.
        """
        delay: float = self._retry_base_delay

        for attempt in range(1, self._max_retries + 1):
            try:
                self.get_logger().info(
                    f"Groq API call attempt {attempt}/{self._max_retries} …"
                )
                response = self._groq_client.chat.completions.create(  # type: ignore[union-attr]
                    model=self._model_name,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    tool_choice="required",
                    tools=TOOL_SCHEMAS,  # type: ignore[arg-type]
                )

                raw_response: str = str(response)
                action_plan: Optional[Dict[str, Any]] = self._parse_tool_call_response(
                    response
                )
                if action_plan is not None:
                    return action_plan, raw_response

                self.get_logger().warning(
                    f"Failed to parse tool-call on attempt {attempt}."
                )
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(
                    f"Groq API error on attempt {attempt}: {exc}"
                )

            if attempt < self._max_retries:
                self.get_logger().info(f"Retrying in {delay:.1f}s …")
                time.sleep(delay)
                delay *= 2.0

        return None, ""

    # ── Response parsing ────────────────────────────────────────────────

    def _parse_tool_call_response(
        self, response: Any
    ) -> Optional[Dict[str, Any]]:
        """Parse a Groq tool-call response into an action plan dictionary.

        Args:
            response: The raw Groq ``ChatCompletion`` object.

        Returns:
            A dictionary conforming to the action plan schema, or None if
            parsing fails.
        """
        try:
            choice = response.choices[0]
            tool_calls = choice.message.tool_calls

            if not tool_calls:
                self.get_logger().warning("No tool calls in LLM response.")
                return None

            tool_call = tool_calls[0]
            function_name: str = tool_call.function.name
            arguments: Dict[str, Any] = json.loads(tool_call.function.arguments)

            mission_id: str = str(uuid4())

            # Normalise waypoints into consistent format
            waypoints: List[Dict[str, float]] = []
            raw_waypoints = arguments.get("waypoints", [])
            if isinstance(raw_waypoints, list):
                for wp in raw_waypoints:
                    if isinstance(wp, dict):
                        waypoints.append(
                            {
                                "x": float(wp.get("x", 0.0)),
                                "y": float(wp.get("y", 0.0)),
                                "theta": float(wp.get("theta", 0.0)),
                            }
                        )

            action_plan: Dict[str, Any] = {
                "mission_id": mission_id,
                "command_type": function_name,
                "waypoints": waypoints,
                "max_velocity": float(arguments.get("max_velocity", 0.3)),
                "priority": int(arguments.get("priority", 5)),
                "rationale": str(
                    arguments.get(
                        "rationale", f"Executed {function_name} via LLM reasoning."
                    )
                ),
            }
            return action_plan
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            self.get_logger().error(f"Error parsing tool-call response: {exc}")
            return None

    # ── Rule-based fallback ─────────────────────────────────────────────

    def _rule_based_parse(self, command: str) -> Dict[str, Any]:
        """Parse a voice command into an action plan using regex heuristics.

        Handles basic patterns:
        - ``go to <location>`` / ``navigate to <location>``
        - ``patrol``
        - ``return to dock`` / ``come back`` / ``go home``
        - ``stop`` / ``halt`` / ``freeze``

        Args:
            command: Raw voice command string.

        Returns:
            An action plan dictionary with deterministic values.
        """
        cmd_lower: str = command.lower().strip()
        mission_id: str = str(uuid4())

        # ── Stop / halt ────────────────────────────────────────────────
        stop_pattern = re.compile(r"\b(stop|halt|freeze|cancel|abort)\b")
        if stop_pattern.search(cmd_lower):
            return {
                "mission_id": mission_id,
                "command_type": "stop",
                "waypoints": [],
                "max_velocity": 0.0,
                "priority": 10,
                "rationale": "Emergency stop requested via voice command.",
            }

        # ── Return to dock / home ──────────────────────────────────────
        dock_pattern = re.compile(
            r"\b(return\s+to\s+dock|go\s+home|come\s+back|return\s+home|dock)\b"
        )
        if dock_pattern.search(cmd_lower):
            return {
                "mission_id": mission_id,
                "command_type": "navigate_to_waypoint",
                "waypoints": [{"x": 1.0, "y": 1.0, "theta": 0.0}],
                "max_velocity": 0.3,
                "priority": 7,
                "rationale": "Returning to charging dock as requested.",
            }

        # ── Patrol ─────────────────────────────────────────────────────
        patrol_pattern = re.compile(r"\b(patrol|sweep|survey|scout)\b")
        if patrol_pattern.search(cmd_lower):
            return {
                "mission_id": mission_id,
                "command_type": "patrol",
                "waypoints": [
                    {"x": 3.0, "y": 4.0, "theta": 0.0},
                    {"x": 7.0, "y": 2.0, "theta": 1.57},
                    {"x": 7.0, "y": 6.0, "theta": 3.14},
                    {"x": 1.0, "y": 1.0, "theta": 0.0},
                ],
                "max_velocity": 0.3,
                "priority": 5,
                "rationale": "Patrol route through all known waypoints.",
            }

        # ── Go to / navigate to <location> ─────────────────────────────
        goto_pattern = re.compile(
            r"\b(?:go\s+to|navigate\s+to|head\s+to|move\s+to|visit)\s+(?:the\s+)?(.+)",
            re.IGNORECASE,
        )
        match = goto_pattern.search(cmd_lower)
        if match:
            location_str: str = match.group(1).strip().rstrip(".")
            coords: Optional[Tuple[float, float]] = _KNOWN_LOCATIONS.get(
                location_str
            )
            if coords is not None:
                return {
                    "mission_id": mission_id,
                    "command_type": "navigate_to_waypoint",
                    "waypoints": [
                        {"x": coords[0], "y": coords[1], "theta": 0.0}
                    ],
                    "max_velocity": 0.3,
                    "priority": 5,
                    "rationale": f"Navigating to {location_str} at {coords}.",
                }
            else:
                # Try to extract numeric coordinates: "go to 3.0 4.0"
                coord_pattern = re.compile(
                    r"(-?\d+\.?\d*)\s*[,\s]\s*(-?\d+\.?\d*)"
                )
                coord_match = coord_pattern.search(location_str)
                if coord_match:
                    x_val = float(coord_match.group(1))
                    y_val = float(coord_match.group(2))
                    return {
                        "mission_id": mission_id,
                        "command_type": "navigate_to_waypoint",
                        "waypoints": [
                            {"x": x_val, "y": y_val, "theta": 0.0}
                        ],
                        "max_velocity": 0.3,
                        "priority": 5,
                        "rationale": f"Navigating to coordinates ({x_val}, {y_val}).",
                    }

        # ── Default: unknown command ───────────────────────────────────
        self.get_logger().warning(
            f"Could not parse command via rules: '{command}'"
        )
        return {
            "mission_id": mission_id,
            "command_type": "unknown",
            "waypoints": [],
            "max_velocity": 0.0,
            "priority": 1,
            "rationale": f"Unable to parse command: '{command}'. Please rephrase.",
        }

    # ── Memory helpers ──────────────────────────────────────────────────

    def _get_recent_commands(self, n: int = 3) -> str:
        """Retrieve the last *n* commands from Redis via MemoryManager.

        Args:
            n: Number of recent commands to retrieve.

        Returns:
            A formatted string listing recent commands, or a placeholder
            message if unavailable.
        """
        if self._memory_manager is None:
            return "No command history available."

        try:
            commands: List[str] = self._memory_manager.get_recent_commands(count=n)
            if not commands:
                return "No previous commands recorded."
            return "\n".join(
                f"  {i + 1}. {cmd}" for i, cmd in enumerate(commands)
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(
                f"Failed to retrieve recent commands: {exc}"
            )
            return "Command history temporarily unavailable."

    def _get_similar_missions(self, query: str, top_k: int = 3) -> str:
        """Retrieve top-k semantically similar past missions via FAISS.

        Args:
            query: The current voice command used as the search query.
            top_k: Number of similar missions to retrieve.

        Returns:
            A formatted string of similar past missions, or a placeholder
            message if unavailable.
        """
        if self._memory_manager is None:
            return "No past mission data available."

        try:
            results: List[Dict[str, Any]] = (
                self._memory_manager.retrieve_similar(
                    query=query, k=top_k
                )
            )
            missions: List[Dict[str, Any]] = []
            for r in results:
                meta = r.get("metadata", {})
                missions.append({
                    "command": r.get("text", "unknown"),
                    "result": meta.get("result", "unknown"),
                    "score": r.get("score", 0.0),
                })
            if not missions:
                return "No similar past missions found."
            lines: List[str] = []
            for i, m in enumerate(missions):
                cmd = m.get("command", "unknown")
                result = m.get("result", "unknown")
                score = m.get("score", 0.0)
                lines.append(
                    f"  {i + 1}. \"{cmd}\" — result: {result} "
                    f"(similarity: {score:.2f})"
                )
            return "\n".join(lines)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(
                f"Failed to search similar missions: {exc}"
            )
            return "Mission history temporarily unavailable."

    def _log_interaction(
        self,
        command: str,
        system_prompt: str,
        llm_response: str,
        action_plan: Dict[str, Any],
    ) -> None:
        """Log the full interaction to SQLite via MemoryManager.

        Also stores the command in Redis for recent-command retrieval and
        indexes it in FAISS for future semantic search.

        Args:
            command: The original voice command.
            system_prompt: The full system prompt sent to the LLM.
            llm_response: The raw LLM response string.
            action_plan: The parsed action plan dictionary.
        """
        if self._memory_manager is None:
            return

        try:
            self._memory_manager.log_session(
                raw_command=command,
                parsed_intent=action_plan.get("command_type", "unknown"),
                waypoints_json=json.dumps(action_plan.get("waypoints", [])),
                llm_prompt=system_prompt,
                llm_response=llm_response,
            )
            self._memory_manager.push_command(command)
            self._memory_manager.add_to_index(
                text=command,
                metadata={
                    "result": action_plan.get("command_type", "unknown"),
                    "mission_id": action_plan.get("mission_id", ""),
                },
            )
            self.get_logger().debug("Interaction logged to persistent storage.")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"Failed to log interaction: {exc}")


def main(args: list[str] | None = None) -> None:
    """Entry point for the llm_reasoning node.

    Args:
        args: Command-line arguments forwarded to ``rclpy.init``.
    """
    rclpy.init(args=args)
    node = LLMReasoningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt received — shutting down.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
