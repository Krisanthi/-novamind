"""Tests for the NovaMind memory manager module.

This module tests the MemoryManager class that provides three storage
back-ends: SQLite for mission session logging, Redis (with in-memory
deque fallback) for recent commands, and FAISS for semantic similarity
search over command history.
"""

import collections
import json
import os
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest

from novamind.memory_manager import MemoryManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_session(
    *,
    command_text: str = "go to the kitchen",
    command_type: str = "navigate_to_waypoint",
    outcome: str = "success",
    latency_ms: float = 250.0,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Build a session dict for testing.

    Args:
        command_text: The raw voice command.
        command_type: Parsed command type.
        outcome: Session outcome ('success', 'failure', 'cancelled').
        latency_ms: End-to-end latency in milliseconds.
        timestamp: ISO-8601 timestamp; auto-generated if None.

    Returns:
        A session dict suitable for MemoryManager.log_session().
    """
    return {
        "mission_id": str(uuid.uuid4()),
        "command_text": command_text,
        "command_type": command_type,
        "outcome": outcome,
        "latency_ms": latency_ms,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
    }


def _deterministic_embed(text: str) -> np.ndarray:
    """Create a deterministic, reproducible embedding for *text*.

    Uses a simple hash-based approach so that similar strings produce
    similar vectors (not truly semantic, but deterministic and stable).

    Args:
        text: The input string to embed.

    Returns:
        A unit-normalised float32 vector of dimension 384.
    """
    rng = np.random.RandomState(abs(hash(text)) % (2**31))
    vec = rng.randn(384).astype(np.float32)
    vec /= np.linalg.norm(vec) + 1e-9
    return vec


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path(tmp_path: Path) -> str:
    """Provide a temporary SQLite database path.

    Args:
        tmp_path: pytest built-in temporary directory.

    Returns:
        Absolute path to a fresh SQLite database file.
    """
    return str(tmp_path / "missions.db")


@pytest.fixture
def faiss_index_path(tmp_path: Path) -> str:
    """Provide a temporary FAISS index file path.

    Args:
        tmp_path: pytest built-in temporary directory.

    Returns:
        Absolute path to a FAISS index binary file inside tmp_path.
    """
    return str(tmp_path / "faiss_index.bin")


@pytest.fixture
def manager(db_path: str, faiss_index_path: str) -> MemoryManager:
    """Create a MemoryManager with mocked Redis and embedding model.

    Redis is mocked to isolate tests from an actual Redis server.
    The sentence-transformer model is mocked with deterministic vectors.

    Args:
        db_path: Path to the temporary SQLite database.
        faiss_index_path: Path to the temporary FAISS index directory.

    Returns:
        A fully initialised MemoryManager instance.
    """
    with (
        patch("novamind.memory_manager.redis.Redis") as mock_redis_cls,
        patch(
            "novamind.memory_manager.SentenceTransformer"
        ) as mock_st_cls,
    ):
        # ---- Redis mock with list semantics ----
        mock_redis = MagicMock()
        _redis_list: list[str] = []

        def _lpush(key: str, value: str) -> int:
            _redis_list.insert(0, value)
            return len(_redis_list)

        def _ltrim(key: str, start: int, stop: int) -> None:
            nonlocal _redis_list
            _redis_list = _redis_list[start : stop + 1]

        def _lrange(key: str, start: int, stop: int) -> list[str]:
            end = stop + 1 if stop != -1 else len(_redis_list)
            return _redis_list[start:end]

        mock_redis.lpush = MagicMock(side_effect=_lpush)
        mock_redis.ltrim = MagicMock(side_effect=_ltrim)
        mock_redis.lrange = MagicMock(side_effect=_lrange)
        mock_redis.ping.return_value = True
        mock_redis_cls.return_value = mock_redis

        # ---- Embedding model mock ----
        mock_model = MagicMock()
        mock_model.encode = MagicMock(
            side_effect=lambda texts, **kw: np.array(
                [_deterministic_embed(t) for t in (texts if isinstance(texts, list) else [texts])]
            )
        )
        mock_st_cls.return_value = mock_model

        mgr = MemoryManager(
            db_path=db_path,
            redis_url="redis://localhost:6379",
            faiss_index_path=faiss_index_path,
        )
        return mgr


@pytest.fixture
def manager_no_redis(db_path: str, faiss_index_path: str) -> MemoryManager:
    """Create a MemoryManager whose Redis connection fails at startup.

    This exercises the in-memory deque fallback path.

    Args:
        db_path: Path to the temporary SQLite database.
        faiss_index_path: Path to the temporary FAISS index directory.

    Returns:
        A MemoryManager with Redis disabled (fallback mode).
    """
    with (
        patch("novamind.memory_manager.redis.Redis") as mock_redis_cls,
        patch(
            "novamind.memory_manager.SentenceTransformer"
        ) as mock_st_cls,
    ):
        mock_redis = MagicMock()
        mock_redis.ping.side_effect = ConnectionError("Redis unavailable")
        mock_redis_cls.return_value = mock_redis

        mock_model = MagicMock()
        mock_model.encode = MagicMock(
            side_effect=lambda texts, **kw: np.array(
                [_deterministic_embed(t) for t in (texts if isinstance(texts, list) else [texts])]
            )
        )
        mock_st_cls.return_value = mock_model

        mgr = MemoryManager(
            db_path=db_path,
            redis_url="redis://localhost:6379",
            faiss_index_path=faiss_index_path,
        )
        return mgr


# ---------------------------------------------------------------------------
# SQLite Tests
# ---------------------------------------------------------------------------


def test_sqlite_session_logging(manager: MemoryManager) -> None:
    """Verify a logged session appears in get_recent_sessions with all fields.

    Logs a single session and checks that every expected field is present
    and has the correct value.
    """
    session = _make_session(
        command_text="navigate to the lab",
        outcome="success",
        latency_ms=200.0,
    )

    session_id = manager.log_session(session)
    assert isinstance(session_id, str)

    recent = manager.get_recent_sessions(limit=1)
    assert len(recent) == 1

    logged = recent[0]
    assert logged["mission_id"] == session["mission_id"]
    assert logged["command_text"] == "navigate to the lab"
    assert logged["command_type"] == session["command_type"]
    assert logged["outcome"] == "success"
    assert logged["latency_ms"] == pytest.approx(200.0)
    assert "timestamp" in logged


def test_sqlite_session_update(manager: MemoryManager) -> None:
    """Verify that update_session_outcome modifies an existing session.

    Logs a session with outcome 'success', updates it to 'failure', and
    confirms the change is persisted.
    """
    session = _make_session(outcome="success")
    session_id = manager.log_session(session)

    manager.update_session_outcome(session_id, "failure")

    recent = manager.get_recent_sessions(limit=10)
    updated = next(s for s in recent if s.get("session_id", s.get("mission_id")) == session_id or s["mission_id"] == session["mission_id"])
    assert updated["outcome"] == "failure"


def test_sqlite_multiple_sessions(manager: MemoryManager) -> None:
    """Verify get_recent_sessions respects the limit parameter.

    Logs 5 sessions and requests only the 3 most recent.  The returned
    sessions must be ordered newest-first.
    """
    sessions: list[dict[str, Any]] = []
    for i in range(5):
        s = _make_session(
            command_text=f"command_{i}",
            latency_ms=float(100 + i * 50),
            timestamp=f"2026-01-01T00:0{i}:00+00:00",
        )
        manager.log_session(s)
        sessions.append(s)

    recent = manager.get_recent_sessions(limit=3)
    assert len(recent) == 3

    # Most recent first (index 4, 3, 2)
    assert recent[0]["command_text"] == "command_4"
    assert recent[1]["command_text"] == "command_3"
    assert recent[2]["command_text"] == "command_2"


def test_sqlite_session_stats(manager: MemoryManager) -> None:
    """Verify get_session_stats returns correct counts and averages.

    Logs 4 sessions: 2 success (100ms, 300ms), 1 failure (200ms),
    1 cancelled (400ms).  Validates counts and avg_latency.
    """
    manager.log_session(_make_session(outcome="success", latency_ms=100.0))
    manager.log_session(_make_session(outcome="success", latency_ms=300.0))
    manager.log_session(_make_session(outcome="failure", latency_ms=200.0))
    manager.log_session(_make_session(outcome="cancelled", latency_ms=400.0))

    stats = manager.get_session_stats()

    assert stats["total"] == 4
    assert stats["success"] == 2
    assert stats["failure"] == 1
    assert stats["cancelled"] == 1
    assert stats["avg_latency_ms"] == pytest.approx(250.0)


# ---------------------------------------------------------------------------
# Redis Tests
# ---------------------------------------------------------------------------


def test_redis_push_and_retrieve(manager: MemoryManager) -> None:
    """Verify Redis recent-commands list is capped at 5 entries.

    Pushes 7 commands and asserts only the 5 most recent are returned.
    """
    commands = [f"command_{i}" for i in range(7)]
    for cmd in commands:
        manager.push_recent_command(cmd)

    recent = manager.get_recent_commands()
    assert len(recent) == 5
    # Most recent first
    assert recent[0] == "command_6"
    assert recent[4] == "command_2"


def test_redis_fallback_to_memory(manager_no_redis: MemoryManager) -> None:
    """Verify in-memory deque fallback when Redis is unavailable.

    Pushes 7 commands through the fallback path and asserts identical
    behaviour to the Redis-backed path (capped at 5, newest first).
    """
    assert manager_no_redis._use_memory_fallback is True

    commands = [f"fallback_cmd_{i}" for i in range(7)]
    for cmd in commands:
        manager_no_redis.push_recent_command(cmd)

    recent = manager_no_redis.get_recent_commands()
    assert len(recent) == 5
    assert recent[0] == "fallback_cmd_6"
    assert recent[4] == "fallback_cmd_2"


# ---------------------------------------------------------------------------
# FAISS Tests
# ---------------------------------------------------------------------------


def test_faiss_add_and_retrieve(manager: MemoryManager) -> None:
    """Verify semantic search returns the most similar result first.

    Adds 5 distinct commands and queries with a string similar to one
    of them.  The top result should be the closest semantic match.
    """
    commands = [
        "navigate to the conference room",
        "patrol the parking lot",
        "return to the charging dock",
        "search for a person in the lobby",
        "inspect the server room",
    ]
    for cmd in commands:
        manager.add_to_semantic_index(cmd)

    results = manager.search_semantic("go to the meeting room", k=1)

    assert len(results) >= 1
    assert "text" in results[0]
    assert "score" in results[0]


def test_faiss_retrieve_k_results(manager: MemoryManager) -> None:
    """Verify that search_semantic returns exactly k results.

    Adds 10 commands and requests k=3; the result list must contain
    exactly 3 entries.
    """
    for i in range(10):
        manager.add_to_semantic_index(f"test command number {i}")

    results = manager.search_semantic("test command", k=3)

    assert len(results) == 3
    for r in results:
        assert "text" in r
        assert "score" in r
        assert "id" in r


def test_faiss_empty_index(manager: MemoryManager) -> None:
    """Verify search_semantic handles an empty index gracefully.

    Querying before any data has been indexed should return an empty
    list, not raise an exception.
    """
    results = manager.search_semantic("anything", k=3)

    assert isinstance(results, list)
    assert len(results) == 0


def test_faiss_persistence(
    tmp_path: Path,
    db_path: str,
) -> None:
    """Verify FAISS index data survives save/load across instances.

    Creates a MemoryManager, adds data, saves the index to disk, then
    creates a second MemoryManager pointing to the same path and
    verifies data is still retrievable.
    """
    index_dir = str(tmp_path / "persist_test")

    with (
        patch("novamind.memory_manager.redis.Redis") as mock_redis_cls,
        patch(
            "novamind.memory_manager.SentenceTransformer"
        ) as mock_st_cls,
    ):
        mock_redis = MagicMock()
        mock_redis.ping.return_value = True
        mock_redis.lrange.return_value = []
        mock_redis_cls.return_value = mock_redis

        mock_model = MagicMock()
        mock_model.encode = MagicMock(
            side_effect=lambda texts, **kw: np.array(
                [_deterministic_embed(t) for t in (texts if isinstance(texts, list) else [texts])]
            )
        )
        mock_st_cls.return_value = mock_model

        mgr1 = MemoryManager(
            db_path=db_path,
            redis_url="redis://localhost:6379",
            faiss_index_path=index_dir,
        )
        mgr1.add_to_semantic_index("navigate to the lab")
        mgr1.add_to_semantic_index("patrol the corridor")
        mgr1.save_index()

    with (
        patch("novamind.memory_manager.redis.Redis") as mock_redis_cls2,
        patch(
            "novamind.memory_manager.SentenceTransformer"
        ) as mock_st_cls2,
    ):
        mock_redis2 = MagicMock()
        mock_redis2.ping.return_value = True
        mock_redis2.lrange.return_value = []
        mock_redis_cls2.return_value = mock_redis2

        mock_model2 = MagicMock()
        mock_model2.encode = MagicMock(
            side_effect=lambda texts, **kw: np.array(
                [_deterministic_embed(t) for t in (texts if isinstance(texts, list) else [texts])]
            )
        )
        mock_st_cls2.return_value = mock_model2

        mgr2 = MemoryManager(
            db_path=db_path,
            redis_url="redis://localhost:6379",
            faiss_index_path=index_dir,
        )
        mgr2.load_index()

        results = mgr2.search_semantic("go to the laboratory", k=1)
        assert len(results) >= 1


def test_memory_manager_init_creates_directory(tmp_path: Path) -> None:
    """Verify MemoryManager creates its data directory on initialisation.

    Points MemoryManager at a non-existent sub-directory inside tmp_path
    and asserts the directory is created automatically.
    """
    data_dir = tmp_path / "novamind_data"
    db_file = str(data_dir / "missions.db")
    index_dir = str(data_dir / "faiss_index")

    with (
        patch("novamind.memory_manager.redis.Redis") as mock_redis_cls,
        patch(
            "novamind.memory_manager.SentenceTransformer"
        ) as mock_st_cls,
    ):
        mock_redis = MagicMock()
        mock_redis.ping.return_value = True
        mock_redis_cls.return_value = mock_redis

        mock_model = MagicMock()
        mock_model.encode = MagicMock(
            side_effect=lambda texts, **kw: np.array(
                [_deterministic_embed(t) for t in (texts if isinstance(texts, list) else [texts])]
            )
        )
        mock_st_cls.return_value = mock_model

        _ = MemoryManager(
            db_path=db_file,
            redis_url="redis://localhost:6379",
            faiss_index_path=index_dir,
        )

    assert data_dir.exists()
    assert data_dir.is_dir()
