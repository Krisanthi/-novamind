"""Persistent memory manager for NovaMind.

Provides short-term (Redis), long-term (SQLite), and semantic (FAISS)
memory backends for storing, retrieving, and searching mission data.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sqlite3
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

import redis  # type: ignore[import-untyped]

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_DEFAULT_DB_DIR = os.path.join(os.path.expanduser("~"), ".novamind")
_DEFAULT_DB_PATH = os.path.join(_DEFAULT_DB_DIR, "sessions.db")
_DEFAULT_FAISS_PATH = os.path.join(_DEFAULT_DB_DIR, "faiss_index.bin")
_DEFAULT_METADATA_PATH = os.path.join(_DEFAULT_DB_DIR, "faiss_metadata.pkl")
_DEFAULT_REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
_DEFAULT_REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
_DEFAULT_REDIS_DB = 0
_DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_EMBEDDING_DIM = 384
_REDIS_KEY = "novamind:recent_commands"
_SHORT_TERM_MAXLEN = 5

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id TEXT,
    timestamp TEXT NOT NULL,
    raw_command TEXT NOT NULL,
    command_text TEXT,
    command_type TEXT,
    parsed_intent TEXT,
    waypoints_json TEXT,
    outcome TEXT DEFAULT 'pending',
    duration_s REAL DEFAULT 0.0,
    latency_ms REAL DEFAULT 0.0,
    llm_latency_ms REAL DEFAULT 0.0,
    llm_model TEXT,
    llm_prompt TEXT,
    llm_response TEXT
);
"""


class MemoryManager:
    """Manages short-term and long-term memory for NovaMind.

    Short-term: Redis capped list for last N commands.
    Long-term: SQLite for full session logging.
    Semantic: FAISS + sentence-transformers for similarity search.

    Attributes:
        db_path: Filesystem path to the SQLite database.
        faiss_index_path: Filesystem path to the persisted FAISS index.
        embedding_model_name: HuggingFace model id for sentence embeddings.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        db_path: str = _DEFAULT_DB_PATH,
        redis_host: str = _DEFAULT_REDIS_HOST,
        redis_port: int = _DEFAULT_REDIS_PORT,
        redis_db: int = _DEFAULT_REDIS_DB,
        redis_url: Optional[str] = None,
        faiss_index_path: str = _DEFAULT_FAISS_PATH,
        embedding_model: str = _DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        """Initialise all three memory backends.

        Args:
            db_path: Path to the SQLite database file.
            redis_host: Redis server hostname (used when *redis_url* is
                not provided).
            redis_port: Redis server port (used when *redis_url* is not
                provided).
            redis_db: Redis database number.
            redis_url: Full Redis URL, e.g. ``redis://localhost:6379``.
                When supplied the host and port are parsed from the URL
                and *redis_host* / *redis_port* are ignored.
            faiss_index_path: Path to the FAISS index binary file.
            embedding_model: HuggingFace sentence-transformers model id.
        """
        # Parse redis_url when provided
        if redis_url is not None:
            parsed = urlparse(redis_url)
            redis_host = parsed.hostname or redis_host
            redis_port = parsed.port or redis_port
            if parsed.path and parsed.path != "/":
                try:
                    redis_db = int(parsed.path.lstrip("/"))
                except ValueError:
                    pass

        self.db_path: str = db_path
        self.faiss_index_path: str = faiss_index_path
        self.embedding_model_name: str = embedding_model

        # Ensure base directory exists
        base_dir = os.path.dirname(self.db_path)
        os.makedirs(base_dir, exist_ok=True)
        faiss_dir = os.path.dirname(self.faiss_index_path)
        if faiss_dir:
            os.makedirs(faiss_dir, exist_ok=True)

        # --- SQLite ---
        self._init_sqlite()

        # --- Redis (with graceful fallback) ---
        self._redis_available: bool = False
        self._fallback_deque: deque[str] = deque(maxlen=_SHORT_TERM_MAXLEN)
        self._init_redis(redis_host, redis_port, redis_db)
        self._use_memory_fallback: bool = not self._redis_available

        # --- FAISS + Sentence Transformers ---
        self._faiss_lock = threading.Lock()
        self._metadata: List[Dict[str, Any]] = []
        self._texts: List[str] = []
        self._metadata_path: str = os.path.splitext(self.faiss_index_path)[0] + "_metadata.pkl"
        self._init_faiss()

    # ------------------------------------------------------------------
    # SQLite helpers
    # ------------------------------------------------------------------

    def _init_sqlite(self) -> None:
        """Create the SQLite database and sessions table if they do not exist."""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.execute(_CREATE_TABLE_SQL)
            conn.commit()
            conn.close()
            logger.info("SQLite database initialised at %s", self.db_path)
        except sqlite3.Error as exc:
            logger.error("Failed to initialise SQLite: %s", exc)
            raise

    def _get_connection(self) -> sqlite3.Connection:
        """Return a new SQLite connection with row-factory enabled.

        Returns:
            A ``sqlite3.Connection`` configured to return ``sqlite3.Row``
            objects.
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------
    # SQLite public API
    # ------------------------------------------------------------------

    def log_session(
        self,
        raw_command: Union[str, Dict[str, Any]] = "",
        parsed_intent: Optional[str] = None,
        waypoints_json: Optional[str] = None,
        llm_latency_ms: float = 0.0,
        llm_model: Optional[str] = None,
        llm_prompt: Optional[str] = None,
        llm_response: Optional[str] = None,
    ) -> str:
        """Insert a new session record and return its id as a string.

        This method supports two calling conventions:

        1. **Dict mode** — pass a single dict as the first positional
           argument.  The dict may contain keys: ``mission_id``,
           ``command_text``, ``command_type``, ``outcome``,
           ``latency_ms``, and ``timestamp``.
        2. **Keyword mode** — the legacy API where ``raw_command`` is a
           plain string and remaining fields are passed as keyword args.

        Args:
            raw_command: Either a raw command string **or** a session dict
                with the keys described above.
            parsed_intent: LLM-parsed intent string (keyword mode only).
            waypoints_json: JSON-encoded list of waypoints.
            llm_latency_ms: Round-trip LLM latency in milliseconds.
            llm_model: Identifier of the LLM model used.
            llm_prompt: The prompt sent to the LLM.
            llm_response: The raw response from the LLM.

        Returns:
            The session identifier as a string.  When a dict with a
            ``mission_id`` key is provided the mission_id is returned;
            otherwise the auto-incremented row id is returned.
        """
        # --- Dict mode ---
        if isinstance(raw_command, dict):
            session_dict: Dict[str, Any] = raw_command
            mission_id = str(session_dict.get("mission_id", ""))
            command_text = session_dict.get("command_text", "")
            command_type = session_dict.get("command_type", "")
            outcome = session_dict.get("outcome", "pending")
            latency_ms = float(session_dict.get("latency_ms", 0.0))
            timestamp = session_dict.get(
                "timestamp", datetime.now(timezone.utc).isoformat()
            )
            conn = self._get_connection()
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO sessions
                        (mission_id, timestamp, raw_command, command_text,
                         command_type, outcome, latency_ms, llm_latency_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mission_id,
                        timestamp,
                        command_text,
                        command_text,
                        command_type,
                        outcome,
                        latency_ms,
                        latency_ms,
                    ),
                )
                conn.commit()
                logger.info(
                    "Logged session (mission_id=%s) for command: %s",
                    mission_id,
                    command_text,
                )
                return mission_id
            finally:
                conn.close()

        # --- Legacy keyword mode ---
        timestamp_str = datetime.now(timezone.utc).isoformat()
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                INSERT INTO sessions
                    (timestamp, raw_command, command_text,
                     parsed_intent, waypoints_json,
                     llm_latency_ms, llm_model, llm_prompt, llm_response)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp_str,
                    raw_command,
                    raw_command,
                    parsed_intent,
                    waypoints_json,
                    llm_latency_ms,
                    llm_model,
                    llm_prompt,
                    llm_response,
                ),
            )
            conn.commit()
            session_id: int = cursor.lastrowid  # type: ignore[assignment]
            logger.info("Logged session %d for command: %s", session_id, raw_command)
            return str(session_id)
        finally:
            conn.close()

    def update_session_outcome(
        self,
        session_id: Union[int, str],
        outcome: str,
        duration_s: float = 0.0,
    ) -> None:
        """Update the outcome and duration of an existing session.

        The session can be identified either by its integer row id or by
        its ``mission_id`` string.

        Args:
            session_id: Row id (int) or mission_id (str) of the session.
            outcome: One of ``'success'``, ``'failure'``, ``'cancelled'``.
            duration_s: Mission wall-clock duration in seconds.  Defaults
                to ``0.0`` when not provided.
        """
        conn = self._get_connection()
        try:
            if isinstance(session_id, str):
                conn.execute(
                    "UPDATE sessions SET outcome = ?, duration_s = ? WHERE mission_id = ?",
                    (outcome, duration_s, session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET outcome = ?, duration_s = ? WHERE id = ?",
                    (outcome, duration_s, session_id),
                )
            conn.commit()
            logger.info(
                "Updated session %s: outcome=%s, duration=%.2fs",
                session_id,
                outcome,
                duration_s,
            )
        finally:
            conn.close()

    def get_recent_sessions(self, limit: int = 10) -> List[dict]:
        """Return the most recent *limit* sessions, newest first.

        The returned dicts include both the legacy ``raw_command`` key and
        the newer ``command_text`` / ``mission_id`` aliases so that old
        and new consumers both receive the keys they expect.

        Args:
            limit: Maximum number of rows to return.

        Returns:
            A list of session dicts ordered by descending id.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            results: List[dict] = []
            for row in rows:
                d = dict(row)
                # Ensure command_text and mission_id are always present
                if "command_text" not in d or d["command_text"] is None:
                    d["command_text"] = d.get("raw_command", "")
                if "mission_id" not in d or d["mission_id"] is None:
                    d["mission_id"] = str(d.get("id", ""))
                # Provide session_id alias for convenience
                d.setdefault("session_id", d.get("mission_id") or str(d.get("id", "")))
                results.append(d)
            return results
        finally:
            conn.close()

    def get_all_sessions(self) -> List[dict]:
        """Return every session record.

        Returns:
            A list of all session dicts ordered by ascending id.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute("SELECT * FROM sessions ORDER BY id ASC").fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_session_stats(self) -> dict:
        """Compute aggregate statistics across all sessions.

        Returns:
            A dict with keys: ``total``, ``success``, ``failure``,
            ``cancelled``, ``avg_latency_ms``, and legacy aliases
            ``success_count``, ``fail_count``, ``cancel_count``,
            ``avg_latency``.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*)                                                  AS total,
                    SUM(CASE WHEN outcome = 'success'   THEN 1 ELSE 0 END)    AS success_count,
                    SUM(CASE WHEN outcome IN ('fail', 'failure') THEN 1 ELSE 0 END) AS fail_count,
                    SUM(CASE WHEN outcome IN ('cancel', 'cancelled') THEN 1 ELSE 0 END) AS cancel_count,
                    AVG(llm_latency_ms)                                       AS avg_latency
                FROM sessions
                """
            ).fetchone()
            total = row["total"] or 0
            success_count = row["success_count"] or 0
            fail_count = row["fail_count"] or 0
            cancel_count = row["cancel_count"] or 0
            avg_lat = round(row["avg_latency"] or 0.0, 2)
            return {
                # New canonical keys expected by tests
                "total": total,
                "success": success_count,
                "failure": fail_count,
                "cancelled": cancel_count,
                "avg_latency_ms": avg_lat,
                # Legacy keys for backward compatibility
                "success_count": success_count,
                "fail_count": fail_count,
                "cancel_count": cancel_count,
                "avg_latency": avg_lat,
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Redis short-term memory
    # ------------------------------------------------------------------

    def _init_redis(self, host: str, port: int, db: int) -> None:
        """Attempt to connect to Redis; fall back to an in-memory deque.

        Args:
            host: Redis hostname.
            port: Redis port.
            db: Redis database index.
        """
        try:
            self._redis: Any = redis.Redis(
                host=host, port=port, db=db, decode_responses=True, socket_timeout=2
            )
            self._redis.ping()
            self._redis_available = True
            logger.info("Redis connected at %s:%d/%d", host, port, db)
        except Exception as exc:
            logger.warning(
                "Redis unavailable (%s). Falling back to in-memory deque.", exc
            )
            self._redis_available = False

    def push_command(self, command: str) -> None:
        """Push a command to the short-term memory (most-recent first).

        The list is capped at the last ``_SHORT_TERM_MAXLEN`` entries.

        Args:
            command: The raw command string to store.
        """
        if self._redis_available:
            try:
                self._redis.lpush(_REDIS_KEY, command)
                self._redis.ltrim(_REDIS_KEY, 0, _SHORT_TERM_MAXLEN - 1)
                return
            except Exception as exc:
                logger.warning("Redis push failed (%s), using fallback.", exc)
                self._redis_available = False
                self._use_memory_fallback = True

        self._fallback_deque.appendleft(command)

    def push_recent_command(self, command: str) -> None:
        """Alias for :meth:`push_command`.

        Provided for API compatibility with callers that use the
        ``push_recent_command`` name.

        Args:
            command: The raw command string to store.
        """
        self.push_command(command)

    def get_recent_commands(self, count: int = 5) -> List[str]:
        """Retrieve the most recent commands from short-term memory.

        Args:
            count: Maximum number of commands to return.

        Returns:
            A list of command strings, most-recent first.
        """
        if self._redis_available:
            try:
                return self._redis.lrange(_REDIS_KEY, 0, count - 1)
            except Exception as exc:
                logger.warning("Redis read failed (%s), using fallback.", exc)
                self._redis_available = False
                self._use_memory_fallback = True

        return list(self._fallback_deque)[:count]

    # ------------------------------------------------------------------
    # FAISS semantic memory
    # ------------------------------------------------------------------

    def _init_faiss(self) -> None:
        """Initialise the sentence-transformer model and load/create the FAISS index."""
        try:
            self._encoder: SentenceTransformer = SentenceTransformer(
                self.embedding_model_name
            )
            logger.info("Loaded embedding model: %s", self.embedding_model_name)
        except Exception as exc:
            logger.error("Failed to load embedding model: %s", exc)
            raise

        self._load_or_create_index()

    def _load_or_create_index(self) -> None:
        """Load a FAISS index from disk or create an empty one.

        Also loads the parallel metadata list from a pickle sidecar file.
        """
        with self._faiss_lock:
            if os.path.isfile(self.faiss_index_path) and os.path.isfile(
                self._metadata_path
            ):
                try:
                    self._index = faiss.read_index(self.faiss_index_path)
                    with open(self._metadata_path, "rb") as fh:
                        stored = pickle.load(fh)
                    self._metadata = stored.get("metadata", [])
                    self._texts = stored.get("texts", [])
                    logger.info(
                        "Loaded FAISS index with %d vectors from %s",
                        self._index.ntotal,
                        self.faiss_index_path,
                    )
                    return
                except Exception as exc:
                    logger.warning(
                        "Failed to load existing FAISS index (%s). Creating new.", exc
                    )

            self._index = faiss.IndexFlatL2(_EMBEDDING_DIM)
            self._metadata = []
            self._texts = []
            logger.info("Created new FAISS IndexFlatL2 (dim=%d)", _EMBEDDING_DIM)

    def _save_index(self) -> None:
        """Persist the FAISS index and metadata to disk."""
        with self._faiss_lock:
            try:
                faiss.write_index(self._index, self.faiss_index_path)
                with open(self._metadata_path, "wb") as fh:
                    pickle.dump(
                        {"metadata": self._metadata, "texts": self._texts}, fh
                    )
                logger.info(
                    "Saved FAISS index (%d vectors) to %s",
                    self._index.ntotal,
                    self.faiss_index_path,
                )
            except Exception as exc:
                logger.error("Failed to save FAISS index: %s", exc)

    def add_to_index(self, text: str, metadata: Dict[str, Any]) -> None:
        """Encode *text* and add the resulting vector to the FAISS index.

        The metadata dict is stored in a parallel list so it can be
        returned alongside search results.

        Args:
            text: The text to encode and index.
            metadata: Arbitrary metadata to associate with this entry.
        """
        embedding = self._encoder.encode([text], convert_to_numpy=True).astype(
            np.float32
        )
        with self._faiss_lock:
            self._index.add(embedding)
            self._texts.append(text)
            self._metadata.append(metadata)
        self._save_index()
        logger.info("Added text to FAISS index (total=%d)", self._index.ntotal)

    def add_to_semantic_index(
        self, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add *text* to the semantic FAISS index.

        This is a convenience wrapper around :meth:`add_to_index` that
        defaults *metadata* to an empty dict when not provided.

        Args:
            text: The text to encode and index.
            metadata: Optional metadata dict.  Defaults to ``{}``.
        """
        self.add_to_index(text, metadata if metadata is not None else {})

    def retrieve_similar(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """Find the *k* most similar entries to *query*.

        Args:
            query: The text query to search for.
            k: Number of nearest neighbours to return.

        Returns:
            A list of dicts, each containing ``text``, ``metadata``, and
            ``score`` (L2 distance — lower is more similar).
        """
        if self._index.ntotal == 0:
            logger.info("FAISS index is empty; returning no results.")
            return []

        effective_k = min(k, self._index.ntotal)
        query_vec = self._encoder.encode([query], convert_to_numpy=True).astype(
            np.float32
        )

        with self._faiss_lock:
            distances, indices = self._index.search(query_vec, effective_k)

        results: List[Dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                {
                    "text": self._texts[idx],
                    "metadata": self._metadata[idx],
                    "score": float(dist),
                    "id": int(idx),
                }
            )
        return results

    def search_semantic(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """Search the semantic index for entries similar to *query*.

        This is a convenience wrapper around :meth:`retrieve_similar` that
        ensures every result dict includes an ``id`` key.

        Args:
            query: The text query to search for.
            k: Number of nearest neighbours to return.

        Returns:
            A list of result dicts with ``text``, ``metadata``, ``score``,
            and ``id`` keys.
        """
        return self.retrieve_similar(query, k)

    def save_index(self) -> None:
        """Public wrapper for persisting the FAISS index to disk."""
        self._save_index()

    def load_index(self) -> None:
        """Public wrapper for loading the FAISS index from disk."""
        self._load_or_create_index()
