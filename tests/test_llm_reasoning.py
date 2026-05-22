"""Tests for the NovaMind LLM reasoning module.

This module tests the LLMReasoner class responsible for parsing natural
language voice commands into structured robot action plans via the Groq
LLM API, with fallback to a rule-based parser.
"""

import json
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from novamind.llm_reasoning import LLMReasoner


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def groq_api_key() -> str:
    """Provide a dummy Groq API key for testing.

    Returns:
        A placeholder API key string.
    """
    return "test-groq-api-key-00000000"


@pytest.fixture
def reasoner(groq_api_key: str) -> LLMReasoner:
    """Create an LLMReasoner instance with a mocked Groq client.

    Args:
        groq_api_key: The dummy API key fixture.

    Returns:
        A configured LLMReasoner ready for testing.
    """
    with patch("novamind.llm_reasoning.groq.AsyncGroq") as mock_groq_cls:
        mock_client = AsyncMock()
        mock_groq_cls.return_value = mock_client
        instance = LLMReasoner(groq_api_key=groq_api_key)
        instance.client = mock_client
        return instance


@pytest.fixture
def sample_context() -> dict[str, Any]:
    """Provide a representative robot context dictionary.

    Returns:
        A dict with robot_pose, scene_context, recent_commands,
        and past_missions fields.
    """
    return {
        "robot_pose": {"x": 1.0, "y": 2.0, "z": 0.0, "yaw": 0.5},
        "scene_context": "Office floor 2, near elevator bank.",
        "recent_commands": [
            "go to the kitchen",
            "patrol the hallway",
        ],
        "past_missions": [
            {"mission_id": "m-001", "outcome": "success"},
            {"mission_id": "m-002", "outcome": "failure"},
        ],
    }


def _make_tool_call(
    function_name: str,
    arguments: dict[str, Any],
) -> MagicMock:
    """Build a mock Groq tool-call object.

    Args:
        function_name: The tool / function name returned by the LLM.
        arguments: The JSON-serialisable arguments dict.

    Returns:
        A MagicMock that behaves like a Groq ChatCompletionMessageToolCall.
    """
    tool_call = MagicMock()
    tool_call.function.name = function_name
    tool_call.function.arguments = json.dumps(arguments)
    return tool_call


def _make_chat_response(tool_calls: list[MagicMock]) -> MagicMock:
    """Wrap tool calls into a mock Groq chat completion response.

    Args:
        tool_calls: List of mock tool-call objects.

    Returns:
        A MagicMock shaped like groq.types.ChatCompletion.
    """
    message = MagicMock()
    message.tool_calls = tool_calls
    message.content = None

    choice = MagicMock()
    choice.message = message

    response = MagicMock()
    response.choices = [choice]
    return response


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parse_navigate_command(reasoner: LLMReasoner) -> None:
    """Verify parsing of a navigate_to_waypoint tool call.

    Mocks the Groq API to return a navigate_to_waypoint tool call and
    asserts the resulting action plan has the correct command_type,
    waypoints, and max_velocity.
    """
    tool_call = _make_tool_call(
        "navigate_to_waypoint",
        {
            "waypoints": [{"x": 5.0, "y": 3.0, "z": 0.0}],
            "max_velocity": 0.3,
            "priority": "normal",
            "rationale": "User requested navigation to conference room.",
        },
    )
    mock_response = _make_chat_response([tool_call])
    reasoner.client.chat.completions.create = AsyncMock(return_value=mock_response)

    plan = await reasoner.parse_command("go to the conference room")

    assert plan["command_type"] == "navigate_to_waypoint"
    assert len(plan["waypoints"]) == 1
    assert plan["waypoints"][0]["x"] == 5.0
    assert plan["waypoints"][0]["y"] == 3.0
    assert plan["max_velocity"] == pytest.approx(0.3)
    assert "mission_id" in plan


@pytest.mark.asyncio
async def test_parse_patrol_command(reasoner: LLMReasoner) -> None:
    """Verify parsing of a patrol_area tool call.

    Mocks the Groq API to return a patrol_area tool call with multiple
    waypoints and asserts the action plan is structured correctly.
    """
    patrol_waypoints = [
        {"x": 0.0, "y": 0.0, "z": 0.0},
        {"x": 5.0, "y": 0.0, "z": 0.0},
        {"x": 5.0, "y": 5.0, "z": 0.0},
        {"x": 0.0, "y": 5.0, "z": 0.0},
    ]
    tool_call = _make_tool_call(
        "patrol_area",
        {
            "waypoints": patrol_waypoints,
            "max_velocity": 0.25,
            "priority": "normal",
            "rationale": "Patrol the office perimeter.",
        },
    )
    mock_response = _make_chat_response([tool_call])
    reasoner.client.chat.completions.create = AsyncMock(return_value=mock_response)

    plan = await reasoner.parse_command("patrol the office")

    assert plan["command_type"] == "patrol_area"
    assert len(plan["waypoints"]) == 4
    assert plan["max_velocity"] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_parse_return_to_dock(reasoner: LLMReasoner) -> None:
    """Verify parsing of a return_to_dock tool call.

    The dock waypoint should default to the origin (0, 0, 0) when no
    explicit coordinates are provided by the LLM.
    """
    tool_call = _make_tool_call(
        "return_to_dock",
        {
            "waypoints": [{"x": 0.0, "y": 0.0, "z": 0.0}],
            "max_velocity": 0.3,
            "priority": "high",
            "rationale": "Returning to charging dock as requested.",
        },
    )
    mock_response = _make_chat_response([tool_call])
    reasoner.client.chat.completions.create = AsyncMock(return_value=mock_response)

    plan = await reasoner.parse_command("return to the charging dock")

    assert plan["command_type"] == "return_to_dock"
    assert len(plan["waypoints"]) >= 1
    dock = plan["waypoints"][0]
    assert dock["x"] == pytest.approx(0.0)
    assert dock["y"] == pytest.approx(0.0)
    assert dock["z"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_groq_retry_on_failure(reasoner: LLMReasoner) -> None:
    """Verify the retry mechanism handles transient Groq API failures.

    The API is mocked to raise an exception on the first two calls and
    succeed on the third.  The final action plan should be valid.
    """
    successful_tool_call = _make_tool_call(
        "navigate_to_waypoint",
        {
            "waypoints": [{"x": 1.0, "y": 1.0, "z": 0.0}],
            "max_velocity": 0.3,
            "priority": "normal",
            "rationale": "Navigating after retry.",
        },
    )
    success_response = _make_chat_response([successful_tool_call])

    reasoner.client.chat.completions.create = AsyncMock(
        side_effect=[
            Exception("Groq API rate limit exceeded"),
            Exception("Groq API internal error"),
            success_response,
        ]
    )

    with patch("asyncio.sleep", new_callable=AsyncMock):
        plan = await reasoner.parse_command("go to the lobby")

    assert plan["command_type"] == "navigate_to_waypoint"
    assert plan["waypoints"][0]["x"] == pytest.approx(1.0)
    assert reasoner.client.chat.completions.create.call_count == 3


@pytest.mark.parametrize(
    "command, expected_type",
    [
        ("go to the conference room", "navigate_to_waypoint"),
        ("patrol the office", "patrol_area"),
        ("return to dock", "return_to_dock"),
        ("stop", "cancel"),
        ("come back to charging station", "return_to_dock"),
    ],
    ids=[
        "navigate-conference-room",
        "patrol-office",
        "return-dock",
        "stop-cancel",
        "charging-station-dock",
    ],
)
def test_fallback_rule_based_parser(
    reasoner: LLMReasoner,
    command: str,
    expected_type: str,
) -> None:
    """Verify the rule-based fallback parser maps commands correctly.

    Args:
        reasoner: The LLMReasoner fixture.
        command: The raw voice command string.
        expected_type: The expected command_type in the plan.
    """
    plan = reasoner.rule_based_fallback(command)

    assert plan["command_type"] == expected_type
    assert "mission_id" in plan
    assert "waypoints" in plan
    assert "max_velocity" in plan

    if expected_type == "navigate_to_waypoint" and "conference" in command:
        assert any(
            wp.get("label", "") == "conference_room"
            or wp.get("x") is not None
            for wp in plan["waypoints"]
        )


@pytest.mark.asyncio
async def test_invalid_json_handling(reasoner: LLMReasoner) -> None:
    """Verify graceful fallback when the Groq API returns malformed JSON.

    The reasoner should detect the parse failure and fall back to the
    rule-based parser instead of crashing.
    """
    bad_tool_call = MagicMock()
    bad_tool_call.function.name = "navigate_to_waypoint"
    bad_tool_call.function.arguments = "{not valid json!!!"

    mock_response = _make_chat_response([bad_tool_call])
    reasoner.client.chat.completions.create = AsyncMock(return_value=mock_response)

    plan = await reasoner.parse_command("go to the kitchen")

    assert plan is not None
    assert "command_type" in plan
    assert "mission_id" in plan


@pytest.mark.asyncio
async def test_action_plan_schema_validation(reasoner: LLMReasoner) -> None:
    """Verify the action plan contains every required field.

    Required fields: mission_id, command_type, waypoints, max_velocity,
    priority, rationale.
    """
    tool_call = _make_tool_call(
        "navigate_to_waypoint",
        {
            "waypoints": [{"x": 3.0, "y": 4.0, "z": 0.0}],
            "max_velocity": 0.4,
            "priority": "high",
            "rationale": "Schema validation test.",
        },
    )
    mock_response = _make_chat_response([tool_call])
    reasoner.client.chat.completions.create = AsyncMock(return_value=mock_response)

    plan = await reasoner.parse_command("navigate to lab")

    required_fields = [
        "mission_id",
        "command_type",
        "waypoints",
        "max_velocity",
        "priority",
        "rationale",
    ]
    for field in required_fields:
        assert field in plan, f"Missing required field: {field}"

    assert isinstance(plan["waypoints"], list)
    assert isinstance(plan["max_velocity"], (int, float))
    assert isinstance(plan["mission_id"], str)


def test_system_prompt_context_injection(
    reasoner: LLMReasoner,
    sample_context: dict[str, Any],
) -> None:
    """Verify the system prompt embeds all required context sections.

    The prompt must reference the robot's current pose, scene description,
    recent commands, and historical mission outcomes.
    """
    prompt = reasoner._build_system_prompt(sample_context)

    assert "1.0" in prompt and "2.0" in prompt, (
        "Robot pose coordinates should appear in the system prompt."
    )
    assert "Office floor 2" in prompt or "scene" in prompt.lower(), (
        "Scene context should appear in the system prompt."
    )
    assert "kitchen" in prompt.lower() or "recent" in prompt.lower(), (
        "Recent commands should be referenced in the system prompt."
    )
    assert "m-001" in prompt or "past" in prompt.lower() or "mission" in prompt.lower(), (
        "Past missions should be referenced in the system prompt."
    )
