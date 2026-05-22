#!/usr/bin/env python3
"""NovaMind — End-to-End Latency Benchmark.

Measures the voice-command → action-plan latency across multiple trials.
Publishes test commands on /voice_command, subscribes to /action_plan,
and records the round-trip time for each.  Results are saved to a CSV
file and summary statistics are printed to stdout.

Usage:
    python3 scripts/benchmark_latency.py [--trials 20] [--output latency_results.csv]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import List, Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class LatencyBenchmarkNode(Node):
    """ROS 2 node that benchmarks voice → action-plan latency.

    Publishes test commands on ``/voice_command`` and measures how long
    it takes for a corresponding ``/action_plan`` response to arrive.

    Attributes:
        _trials: Total number of trials to run.
        _results: List of recorded latencies in seconds.
        _current_trial: Index of the current trial.
        _send_time: Timestamp when the command was published.
        _waiting: Whether we are waiting for a response.
    """

    _TEST_COMMANDS: List[str] = [
        "Go to the conference room",
        "Patrol the office",
        "Return to the charging dock",
        "Navigate to coordinates 5.0 3.0",
        "Search for a person in the lobby",
    ]

    def __init__(self, trials: int = 20, output_csv: str = "latency_results.csv") -> None:
        """Initialize the benchmark node.

        Args:
            trials: Number of benchmark trials to execute.
            output_csv: Path to the output CSV file.
        """
        super().__init__("latency_benchmark")

        self._trials: int = trials
        self._output_csv: str = output_csv
        self._results: List[float] = []
        self._current_trial: int = 0
        self._send_time: float = 0.0
        self._waiting: bool = False

        self._pub_voice = self.create_publisher(String, "/voice_command", 10)
        self._sub_plan = self.create_subscription(
            String, "/action_plan", self._plan_callback, 10
        )

        # Wait 2 seconds for connections to establish, then start
        self._startup_timer = self.create_timer(2.0, self._start_benchmark)

        self.get_logger().info(
            f"LatencyBenchmark initialized: {self._trials} trials, "
            f"output={self._output_csv}"
        )

    def _start_benchmark(self) -> None:
        """Begin the benchmark sequence after startup delay."""
        self._startup_timer.cancel()
        self.get_logger().info("Starting benchmark...")
        self._send_next_command()

    def _send_next_command(self) -> None:
        """Publish the next test command and record the send time."""
        if self._current_trial >= self._trials:
            self._finish_benchmark()
            return

        command: str = self._TEST_COMMANDS[
            self._current_trial % len(self._TEST_COMMANDS)
        ]

        msg = String()
        msg.data = command
        self._send_time = time.monotonic()
        self._waiting = True
        self._pub_voice.publish(msg)

        self.get_logger().info(
            f"Trial {self._current_trial + 1}/{self._trials}: "
            f"Sent '{command}'"
        )

    def _plan_callback(self, msg: String) -> None:
        """Record latency when an action plan response is received.

        Args:
            msg: The action plan response message.
        """
        if not self._waiting:
            return

        latency: float = time.monotonic() - self._send_time
        self._results.append(latency)
        self._waiting = False

        self.get_logger().info(
            f"Trial {self._current_trial + 1}: latency = {latency:.4f}s"
        )

        self._current_trial += 1

        # Small delay before next trial
        self.create_timer(0.5, self._send_next_after_delay)

    def _send_next_after_delay(self) -> None:
        """Send the next command after a brief inter-trial delay."""
        # Cancel the one-shot timer
        self._send_next_command()

    def _finish_benchmark(self) -> None:
        """Compute statistics, write CSV, and shut down."""
        n: int = len(self._results)
        if n == 0:
            self.get_logger().error("No results collected. Is the AI stack running?")
            rclpy.shutdown()
            return

        mean_lat: float = sum(self._results) / n
        min_lat: float = min(self._results)
        max_lat: float = max(self._results)
        sorted_results: List[float] = sorted(self._results)
        p50: float = sorted_results[n // 2]
        p95_idx: int = min(int(n * 0.95), n - 1)
        p95: float = sorted_results[p95_idx]

        self.get_logger().info("\n" + "=" * 60)
        self.get_logger().info("  NovaMind Latency Benchmark Results")
        self.get_logger().info("=" * 60)
        self.get_logger().info(f"  Trials:      {n}")
        self.get_logger().info(f"  Mean:        {mean_lat:.4f}s")
        self.get_logger().info(f"  Min:         {min_lat:.4f}s")
        self.get_logger().info(f"  Max:         {max_lat:.4f}s")
        self.get_logger().info(f"  P50:         {p50:.4f}s")
        self.get_logger().info(f"  P95:         {p95:.4f}s")
        self.get_logger().info("=" * 60)

        # Write CSV
        with open(self._output_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["trial", "latency_s"])
            for idx, lat in enumerate(self._results, start=1):
                writer.writerow([idx, f"{lat:.6f}"])
            writer.writerow([])
            writer.writerow(["statistic", "value_s"])
            writer.writerow(["mean", f"{mean_lat:.6f}"])
            writer.writerow(["min", f"{min_lat:.6f}"])
            writer.writerow(["max", f"{max_lat:.6f}"])
            writer.writerow(["p50", f"{p50:.6f}"])
            writer.writerow(["p95", f"{p95:.6f}"])

        self.get_logger().info(f"Results saved to: {self._output_csv}")

        rclpy.shutdown()


def main() -> None:
    """Entry point for the latency benchmark script."""
    parser = argparse.ArgumentParser(
        description="NovaMind voice→action latency benchmark"
    )
    parser.add_argument(
        "--trials", type=int, default=20,
        help="Number of benchmark trials (default: 20)"
    )
    parser.add_argument(
        "--output", type=str, default="latency_results.csv",
        help="Output CSV file path (default: latency_results.csv)"
    )
    args = parser.parse_args()

    rclpy.init()
    node = LatencyBenchmarkNode(trials=args.trials, output_csv=args.output)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Benchmark interrupted.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
