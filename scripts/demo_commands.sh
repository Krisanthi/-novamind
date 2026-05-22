#!/usr/bin/env bash
# =============================================================================
# NovaMind — Demo Voice Commands Replay Script
# =============================================================================
# This script publishes 5 showcase voice commands in sequence to the
# /voice_command topic, simulating user interactions for demonstration
# purposes.  Run this AFTER the full NovaMind stack is up.
#
# Usage:
#   chmod +x scripts/demo_commands.sh
#   ./scripts/demo_commands.sh
# =============================================================================

set -euo pipefail

TOPIC="/voice_command"
DELAY=8  # seconds between commands

echo "╔══════════════════════════════════════════════╗"
echo "║   NovaMind — Demo Command Replay             ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# ── Command 1: Navigate to the conference room ──────────────────────────────
echo "[1/5] Publishing: 'Go to the conference room'"
ros2 topic pub --once "$TOPIC" std_msgs/msg/String \
  "{data: 'Go to the conference room'}" 2>/dev/null
sleep "$DELAY"

# ── Command 2: Patrol the office ────────────────────────────────────────────
echo "[2/5] Publishing: 'Patrol the entire office'"
ros2 topic pub --once "$TOPIC" std_msgs/msg/String \
  "{data: 'Patrol the entire office'}" 2>/dev/null
sleep "$DELAY"

# ── Command 3: Search for a person ──────────────────────────────────────────
echo "[3/5] Publishing: 'Search for a person in the server room'"
ros2 topic pub --once "$TOPIC" std_msgs/msg/String \
  "{data: 'Search for a person in the server room'}" 2>/dev/null
sleep "$DELAY"

# ── Command 4: Navigate to coordinates ──────────────────────────────────────
echo "[4/5] Publishing: 'Navigate to coordinates 3.0 4.0'"
ros2 topic pub --once "$TOPIC" std_msgs/msg/String \
  "{data: 'Navigate to coordinates 3.0 4.0'}" 2>/dev/null
sleep "$DELAY"

# ── Command 5: Return to dock ──────────────────────────────────────────────
echo "[5/5] Publishing: 'Return to the charging dock'"
ros2 topic pub --once "$TOPIC" std_msgs/msg/String \
  "{data: 'Return to the charging dock'}" 2>/dev/null

echo ""
echo "✓ All 5 demo commands published successfully."
echo "  Check /action_plan and /execution_status topics for results."
