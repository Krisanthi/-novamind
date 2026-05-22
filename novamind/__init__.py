"""
NovaMind — Voice-Commanded Autonomous Navigation Agent for Unitree Go2.

This package provides the complete ROS 2 node pipeline for NovaMind:

* **voice_input_node**      – Captures microphone audio and transcribes it
                               via OpenAI Whisper.
* **llm_reasoning_node**    – Sends transcripts to Groq / Llama 3.3 70B for
                               intent classification, waypoint planning, and
                               semantic memory retrieval (FAISS).
* **safety_validator_node** – Validates planned goals against geofence
                               boundaries, obstacle proximity, battery level,
                               and terrain constraints.
* **nav_executor_node**     – Executes validated navigation goals through the
                               Nav2 Simple Commander API.
* **sensor_fusion_node**    – Fuses LiDAR, camera, and IMU data; runs YOLOv8
                               object detection; feeds SLAM Toolbox.
* **state_manager_node**    – Maintains authoritative robot state in Redis and
                               publishes ``/robot_state`` updates.
* **dashboard_node**        – Streamlit-based telemetry dashboard with live
                               map, mission log, and voice command history.
"""

__version__ = "1.0.0"
