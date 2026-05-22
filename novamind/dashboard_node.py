"""NovaMind Dashboard – ROS 2 node wrapper + Streamlit application.

This single file serves two roles:

1. **ROS 2 node** (``DashboardNode``): subscribes to live topics and writes
   state snapshots to a shared JSON file, then launches the Streamlit app
   as a managed subprocess.
2. **Streamlit app**: renders the interactive dashboard UI, reading from
   both the shared JSON file (live data) and the SQLite database
   (historical data).

When imported by a ROS 2 launch system the ``DashboardNode`` class is used
directly.  When executed by Streamlit the ``if __name__`` / ``--db_path``
guard activates the dashboard UI.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_DB_DIR = os.path.join(os.path.expanduser("~"), ".novamind")
_DEFAULT_DB_PATH = os.path.join(_DEFAULT_DB_DIR, "sessions.db")
_DEFAULT_LIVE_STATE_PATH = os.path.join(_DEFAULT_DB_DIR, "live_state.json")
_DEFAULT_STREAMLIT_PORT = 8501

# ======================================================================
# Part 1 – ROS 2 Node Wrapper
# ======================================================================

try:
    import rclpy  # type: ignore[import-untyped]
    from rclpy.node import Node  # type: ignore[import-untyped]
    from std_msgs.msg import String  # type: ignore[import-untyped]

    _ROS_AVAILABLE = True
except ImportError:
    _ROS_AVAILABLE = False


if _ROS_AVAILABLE:

    class DashboardNode(Node):  # type: ignore[misc]
        """ROS 2 node that bridges live robot topics to the Streamlit dashboard.

        The node subscribes to ``/robot_state``, ``/execution_status``, and
        ``/voice_command``, writes the latest payloads to a shared JSON file,
        and launches Streamlit as a child process.

        Parameters (ROS 2):
            streamlit_port (int): Port for the Streamlit server (default 8501).
            db_path (str): Path to the NovaMind SQLite database.
        """

        def __init__(self) -> None:
            """Initialise the DashboardNode and launch Streamlit."""
            super().__init__("dashboard")

            # Declare parameters
            self.declare_parameter("streamlit_port", _DEFAULT_STREAMLIT_PORT)
            self.declare_parameter("db_path", _DEFAULT_DB_PATH)

            self._port: int = (
                self.get_parameter("streamlit_port").get_parameter_value().integer_value
            )
            self._db_path: str = (
                self.get_parameter("db_path").get_parameter_value().string_value
            )

            self._live_state_path: str = _DEFAULT_LIVE_STATE_PATH
            os.makedirs(os.path.dirname(self._live_state_path), exist_ok=True)

            # Internal state dict
            self._state: Dict[str, Any] = {
                "robot_state": {},
                "execution_status": "",
                "voice_command": "",
                "last_updated": "",
                "trajectory": [],
            }
            self._state_lock = threading.Lock()

            # Write an initial state file
            self._write_state()

            # Subscriptions
            self._sub_robot_state = self.create_subscription(
                String, "/robot_state", self._on_robot_state, 10
            )
            self._sub_exec_status = self.create_subscription(
                String, "/execution_status", self._on_execution_status, 10
            )
            self._sub_voice_cmd = self.create_subscription(
                String, "/voice_command", self._on_voice_command, 10
            )

            # Launch Streamlit
            self._streamlit_proc: Optional[subprocess.Popen[bytes]] = None
            self._launch_streamlit()

            self.get_logger().info(
                "DashboardNode started – Streamlit on port %d", self._port
            )

        # ---- Topic callbacks ----

        def _on_robot_state(self, msg: Any) -> None:
            """Handle ``/robot_state`` messages.

            Args:
                msg: A ``std_msgs/String`` message whose ``data`` field
                    contains a JSON-encoded robot state dict.
            """
            try:
                state_data = json.loads(msg.data)
            except json.JSONDecodeError:
                state_data = {"raw": msg.data}

            with self._state_lock:
                self._state["robot_state"] = state_data
                # Append position to trajectory if available
                if "x" in state_data and "y" in state_data:
                    self._state["trajectory"].append(
                        {
                            "x": state_data["x"],
                            "y": state_data["y"],
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                    # Keep trajectory at a reasonable length
                    if len(self._state["trajectory"]) > 500:
                        self._state["trajectory"] = self._state["trajectory"][-500:]
            self._write_state()

        def _on_execution_status(self, msg: Any) -> None:
            """Handle ``/execution_status`` messages.

            Args:
                msg: A ``std_msgs/String`` message with execution status text.
            """
            with self._state_lock:
                self._state["execution_status"] = msg.data
            self._write_state()

        def _on_voice_command(self, msg: Any) -> None:
            """Handle ``/voice_command`` messages.

            Args:
                msg: A ``std_msgs/String`` message with the recognised voice
                    command text.
            """
            with self._state_lock:
                self._state["voice_command"] = msg.data
            self._write_state()

        # ---- Helpers ----

        def _write_state(self) -> None:
            """Serialise the current state dict to the shared JSON file."""
            with self._state_lock:
                self._state["last_updated"] = datetime.now(timezone.utc).isoformat()
                snapshot = dict(self._state)

            try:
                tmp_path = self._live_state_path + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    json.dump(snapshot, fh, indent=2)
                os.replace(tmp_path, self._live_state_path)
            except OSError as exc:
                self.get_logger().warning("Failed to write live state: %s", exc)

        def _launch_streamlit(self) -> None:
            """Launch the Streamlit dashboard as a subprocess."""
            this_file = os.path.abspath(__file__)
            cmd = [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                this_file,
                "--server.port",
                str(self._port),
                "--server.headless",
                "true",
                "--",
                "--db_path",
                self._db_path,
            ]
            self.get_logger().info("Launching Streamlit: %s", " ".join(cmd))
            try:
                self._streamlit_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except Exception as exc:
                self.get_logger().error("Failed to launch Streamlit: %s", exc)

        def destroy_node(self) -> None:
            """Shut down the Streamlit subprocess and then the ROS node."""
            if self._streamlit_proc is not None:
                self.get_logger().info("Terminating Streamlit subprocess…")
                try:
                    self._streamlit_proc.terminate()
                    self._streamlit_proc.wait(timeout=5)
                except Exception:
                    self._streamlit_proc.kill()
            super().destroy_node()

    def main(args: Optional[List[str]] = None) -> None:
        """ROS 2 entry-point for the dashboard node.

        Args:
            args: Command-line arguments forwarded to ``rclpy.init``.
        """
        rclpy.init(args=args)
        node = DashboardNode()
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.shutdown()


# ======================================================================
# Part 2 – Streamlit Dashboard Application
# ======================================================================


def _run_streamlit_app() -> None:
    """Entry-point for the Streamlit dashboard UI.

    This function is called when the file is executed directly by the
    Streamlit runner.  It reads ``--db_path`` from ``sys.argv`` and renders
    the multi-page dashboard.
    """
    import sqlite3
    import time

    import plotly.express as px  # type: ignore[import-untyped]
    import plotly.graph_objects as go  # type: ignore[import-untyped]
    import streamlit as st  # type: ignore[import-untyped]

    # ---- Page config ----
    st.set_page_config(
        page_title="NovaMind Dashboard",
        page_icon="🤖",
        layout="wide",
    )

    # ---- Parse CLI args ----
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", type=str, default=_DEFAULT_DB_PATH)
    known_args, _ = parser.parse_known_args()
    db_path: str = known_args.db_path
    live_state_path: str = _DEFAULT_LIVE_STATE_PATH

    # ---- Dark theme helper for Plotly ----
    _PLOTLY_TEMPLATE = "plotly_dark"

    # ---- Sidebar navigation ----
    page = st.sidebar.radio(
        "Navigation",
        ["🚀 Live Mission", "📜 History", "📊 Analytics", "🔍 Memory Search"],
    )

    # ==================================================================
    # Page 1 – Live Mission
    # ==================================================================
    if page == "🚀 Live Mission":
        st.title("🤖 NovaMind Mission Control")

        # Read live state
        live_state: Dict[str, Any] = {}
        try:
            if os.path.isfile(live_state_path):
                with open(live_state_path, "r", encoding="utf-8") as fh:
                    live_state = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            st.warning(f"Could not read live state: {exc}")

        if not live_state:
            st.info(
                "No live state data available.  Make sure the DashboardNode "
                "ROS 2 node is running and publishing data."
            )
        else:
            # Current command
            col_cmd, col_status = st.columns([3, 1])
            with col_cmd:
                st.subheader("Current Command")
                voice_cmd = live_state.get("voice_command", "—")
                st.markdown(f"### `{voice_cmd}`")

            with col_status:
                status = live_state.get("execution_status", "unknown")
                colour_map = {
                    "active": "🟢",
                    "failed": "🔴",
                    "complete": "🔵",
                    "pending": "🟡",
                }
                badge = colour_map.get(status.lower(), "⚪")
                st.subheader("Status")
                st.markdown(f"## {badge} {status.upper()}")

            # Robot state details
            robot_state = live_state.get("robot_state", {})
            if robot_state:
                st.subheader("Robot State")
                rs_cols = st.columns(min(len(robot_state), 4))
                for idx, (key, val) in enumerate(robot_state.items()):
                    with rs_cols[idx % len(rs_cols)]:
                        st.metric(label=key, value=str(val))

            # 2-D trajectory plot
            trajectory = live_state.get("trajectory", [])
            if trajectory:
                st.subheader("Real-Time Trajectory")
                xs = [pt["x"] for pt in trajectory]
                ys = [pt["y"] for pt in trajectory]
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name="Path",
                        marker=dict(size=4, color="cyan"),
                        line=dict(width=2, color="cyan"),
                    )
                )
                # Highlight current position
                if xs:
                    fig.add_trace(
                        go.Scatter(
                            x=[xs[-1]],
                            y=[ys[-1]],
                            mode="markers",
                            name="Current",
                            marker=dict(size=14, color="red", symbol="x"),
                        )
                    )
                fig.update_layout(
                    template=_PLOTLY_TEMPLATE,
                    xaxis_title="X (m)",
                    yaxis_title="Y (m)",
                    height=450,
                    margin=dict(l=40, r=40, t=30, b=40),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No trajectory data yet.")

            st.caption(f"Last updated: {live_state.get('last_updated', 'N/A')}")

        # Auto-refresh every 2 seconds
        time.sleep(2)
        st.rerun()

    # ==================================================================
    # Page 2 – History
    # ==================================================================
    elif page == "📜 History":
        st.title("📜 Session History")

        if not os.path.isfile(db_path):
            st.warning("No database found at the configured path.")
        else:
            try:
                conn = sqlite3.connect(db_path)
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY id DESC"
                ).fetchall()
                conn.close()
            except sqlite3.Error as exc:
                st.error(f"Database error: {exc}")
                rows = []

            if not rows:
                st.info("No session records found.")
            else:
                import pandas as pd  # type: ignore[import-untyped]

                df = pd.DataFrame([dict(r) for r in rows])

                # Filter by outcome
                outcomes = ["All"] + sorted(df["outcome"].dropna().unique().tolist())
                selected_outcome = st.selectbox("Filter by outcome", outcomes)
                if selected_outcome != "All":
                    df = df[df["outcome"] == selected_outcome]

                display_cols = [
                    "id",
                    "timestamp",
                    "raw_command",
                    "parsed_intent",
                    "outcome",
                    "duration_s",
                    "llm_latency_ms",
                ]
                available = [c for c in display_cols if c in df.columns]

                def _colour_outcome(val: str) -> str:
                    """Return CSS colour for a given outcome value.

                    Args:
                        val: The outcome string.

                    Returns:
                        A CSS ``color`` property string.
                    """
                    mapping = {
                        "success": "color: #00e676",
                        "fail": "color: #ff1744",
                        "cancel": "color: #ff9100",
                        "pending": "color: #ffea00",
                    }
                    return mapping.get(str(val).lower(), "")

                styled = df[available].style.applymap(
                    _colour_outcome, subset=["outcome"] if "outcome" in available else []
                )
                st.dataframe(styled, use_container_width=True, height=500)

    # ==================================================================
    # Page 3 – Analytics
    # ==================================================================
    elif page == "📊 Analytics":
        st.title("📊 Mission Analytics")

        if not os.path.isfile(db_path):
            st.warning("No database found at the configured path.")
        else:
            try:
                conn = sqlite3.connect(db_path)
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT * FROM sessions ORDER BY id ASC").fetchall()
                conn.close()
            except sqlite3.Error as exc:
                st.error(f"Database error: {exc}")
                rows = []

            if not rows:
                st.info("No session data available for analytics.")
            else:
                import pandas as pd

                df = pd.DataFrame([dict(r) for r in rows])

                # Summary stat cards
                total = len(df)
                success_n = int((df["outcome"] == "success").sum())
                fail_n = int((df["outcome"] == "fail").sum())
                cancel_n = int((df["outcome"] == "cancel").sum())
                avg_lat = round(df["llm_latency_ms"].mean(), 2) if "llm_latency_ms" in df.columns else 0.0
                success_rate = round(success_n / total * 100, 1) if total else 0.0

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Missions", total)
                c2.metric("Avg LLM Latency (ms)", avg_lat)
                c3.metric("Success Rate", f"{success_rate}%")
                c4.metric("Failures", fail_n)

                st.divider()

                col_left, col_right = st.columns(2)

                # Command-type distribution (bar)
                with col_left:
                    st.subheader("Command Types")
                    if "parsed_intent" in df.columns:
                        intent_counts = (
                            df["parsed_intent"]
                            .fillna("unknown")
                            .value_counts()
                            .reset_index()
                        )
                        intent_counts.columns = ["intent", "count"]
                        fig_bar = px.bar(
                            intent_counts,
                            x="intent",
                            y="count",
                            template=_PLOTLY_TEMPLATE,
                            color="intent",
                            title="Command Types Distribution",
                        )
                        fig_bar.update_layout(showlegend=False)
                        st.plotly_chart(fig_bar, use_container_width=True)

                # Outcome pie chart
                with col_right:
                    st.subheader("Outcome Distribution")
                    outcome_counts = (
                        df["outcome"].fillna("unknown").value_counts().reset_index()
                    )
                    outcome_counts.columns = ["outcome", "count"]
                    colour_seq = {
                        "success": "#00e676",
                        "fail": "#ff1744",
                        "cancel": "#ff9100",
                        "pending": "#ffea00",
                        "unknown": "#90a4ae",
                    }
                    fig_pie = px.pie(
                        outcome_counts,
                        names="outcome",
                        values="count",
                        template=_PLOTLY_TEMPLATE,
                        title="Success / Fail / Cancel",
                        color="outcome",
                        color_discrete_map=colour_seq,
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

                # LLM latency over sessions (line)
                st.subheader("LLM Latency Over Sessions")
                if "llm_latency_ms" in df.columns:
                    fig_line = px.line(
                        df,
                        x="id",
                        y="llm_latency_ms",
                        template=_PLOTLY_TEMPLATE,
                        title="LLM Latency (ms) per Session",
                        markers=True,
                    )
                    fig_line.update_traces(line_color="cyan")
                    st.plotly_chart(fig_line, use_container_width=True)

    # ==================================================================
    # Page 4 – Memory Search
    # ==================================================================
    elif page == "🔍 Memory Search":
        st.title("🔍 Semantic Memory Search")
        st.markdown(
            "Search past missions using natural-language queries.  Results are "
            "ranked by semantic similarity using FAISS + sentence-transformers."
        )

        query = st.text_input("Enter your search query", placeholder="e.g. navigate to the kitchen")

        if query:
            with st.spinner("Searching semantic memory…"):
                try:
                    # Import lazily so Streamlit doesn't load heavy deps at startup
                    from novamind.memory_manager import MemoryManager  # type: ignore[import-untyped]

                    mm = MemoryManager(db_path=db_path)
                    results = mm.retrieve_similar(query, k=3)
                except Exception as exc:
                    st.error(f"Memory search failed: {exc}")
                    results = []

            if not results:
                st.info("No similar missions found.  The semantic index may be empty.")
            else:
                for rank, item in enumerate(results, start=1):
                    with st.container():
                        st.markdown(f"---")
                        rc1, rc2 = st.columns([4, 1])
                        with rc1:
                            st.markdown(f"**#{rank}** — `{item.get('text', '')}`")
                            meta = item.get("metadata", {})
                            if meta:
                                outcome = meta.get("outcome", "—")
                                badge_map = {
                                    "success": "🟢",
                                    "fail": "🔴",
                                    "cancel": "🟠",
                                    "pending": "🟡",
                                }
                                badge = badge_map.get(str(outcome).lower(), "⚪")
                                st.markdown(f"Outcome: {badge} **{outcome}**")
                                for mk, mv in meta.items():
                                    if mk != "outcome":
                                        st.caption(f"{mk}: {mv}")
                        with rc2:
                            score = item.get("score", 0.0)
                            similarity = max(0.0, 1.0 - score / 10.0)
                            st.metric("Similarity", f"{similarity:.1%}")


# ======================================================================
# Entry-point guard
# ======================================================================

if __name__ == "__main__" or "--db_path" in str(sys.argv):
    _run_streamlit_app()
