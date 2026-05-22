<![CDATA[<div align="center">

# 🧠 NovaMind

### Voice-Commanded Autonomous Navigation Agent for Unitree Go2

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3100/)
[![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-22314E?style=for-the-badge&logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)
[![Ubuntu 22.04](https://img.shields.io/badge/Ubuntu-22.04-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)](https://releases.ubuntu.com/jammy/)
[![Gazebo Garden](https://img.shields.io/badge/Gazebo-Garden-F58113?style=for-the-badge&logo=gazebo&logoColor=white)](https://gazebosim.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

</div>

---

**NovaMind** is a voice-commanded autonomous navigation agent built for the Unitree Go2 quadruped robot. It fuses cutting-edge large language model reasoning (Groq/Llama 3.3 70B) with OpenAI Whisper speech recognition, real-time YOLO-based perception, SLAM-driven mapping, and the Nav2 autonomous navigation stack — all orchestrated within ROS 2 Humble. Users issue natural-language voice commands such as *"go to the kitchen"* or *"patrol the perimeter and avoid the construction zone"*, and NovaMind translates those directives into safe, validated navigation goals executed on the robot in simulation or on hardware. A semantic memory layer backed by FAISS and Redis enables contextual recall, allowing the agent to learn from prior missions and improve over time.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              NovaMind Pipeline                                  │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   🎤 Voice Input                                                                │
│   ┌──────────────┐    ┌────────────────┐    ┌───────────────────┐               │
│   │  Microphone   │───▶│  Whisper STT   │───▶│   Transcript      │              │
│   │  /audio_raw   │    │  (Local Model) │    │   /voice_text     │              │
│   └──────────────┘    └────────────────┘    └────────┬──────────┘              │
│                                                       │                         │
│   🧠 LLM Reasoning                                   ▼                         │
│   ┌───────────────────────────────────────────────────────────────┐              │
│   │                    Groq / Llama 3.3 70B                       │              │
│   │  ┌─────────────┐  ┌──────────────┐  ┌──────────────────┐     │              │
│   │  │ Intent      │  │ Waypoint     │  │ Context          │     │              │
│   │  │ Classifier  │──▶│ Planner      │──▶│ Memory (FAISS)   │     │              │
│   │  └─────────────┘  └──────────────┘  └──────────────────┘     │              │
│   │                         │                      ▲              │              │
│   │                         ▼                      │              │              │
│   │               /nav_goals (PoseStamped[])       │              │              │
│   └─────────────────────────┬──────────────────────┘              │              │
│                              │                                     │              │
│   🛡️ Safety Validator        ▼                                     │              │
│   ┌──────────────────────────────────────────────┐                │              │
│   │  Geofence Check ─▶ Obstacle Check ─▶ Battery │                │              │
│   │  Terrain Analysis ─▶ Speed Limiter           │                │              │
│   │  /validated_goals                             │                │              │
│   └──────────────────────┬───────────────────────┘                │              │
│                           │                                        │              │
│   🚀 Nav2 Executor        ▼                                       │              │
│   ┌──────────────────────────────────────────────┐                │              │
│   │  Nav2 Simple Commander                        │                │              │
│   │  FollowWaypoints / NavigateToPose             │                │              │
│   │  /cmd_vel ──▶ Unitree Go2 (Sim / HW)         │                │              │
│   └──────────────────────┬───────────────────────┘                │              │
│                           │                                        │              │
│   📡 Sensor Fusion        ▼                                       │              │
│   ┌──────────────────────────────────────────────┐                │              │
│   │  LiDAR ─▶ Camera ─▶ IMU ─▶ Odometry          │───────────────┘              │
│   │  YOLO Object Detection (Ultralytics)          │                              │
│   │  SLAM Toolbox ─▶ Costmap Updates              │   ┌─────────────────┐       │
│   └──────────────────────────────────────────────┘   │  State Manager  │       │
│                                                       │  (Redis)        │       │
│   📊 Dashboard (Streamlit)                            │  /robot_state   │       │
│   ┌──────────────────────────────────────────────┐   └─────────────────┘       │
│   │  Live Map ─ Mission Log ─ Telemetry Charts    │                              │
│   │  Voice Command History ─ System Health        │                              │
│   └──────────────────────────────────────────────┘                              │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## ⚙️ Tech Stack

| Layer               | Technology                                      |
|---------------------|--------------------------------------------------|
| **Speech-to-Text**  | OpenAI Whisper (local, `base.en` model)          |
| **LLM Reasoning**   | Groq Cloud API — Llama 3.3 70B Versatile         |
| **Perception**       | Ultralytics YOLOv8 (object detection)            |
| **SLAM**             | SLAM Toolbox (ROS 2)                             |
| **Navigation**       | Nav2 (planner, controller, recovery behaviors)   |
| **Semantic Memory**  | FAISS + Sentence-Transformers                    |
| **State Management** | Redis 7+                                         |
| **Simulation**       | Gazebo Garden (Ignition Fortress compatible)     |
| **Visualization**    | RViz2, Streamlit + Plotly                        |
| **Robot Platform**   | Unitree Go2 (quadruped)                          |
| **Middleware**        | ROS 2 Humble Hawksbill                           |
| **Language**          | Python 3.10                                      |

---

## 📋 Prerequisites

Ensure the following are installed and configured on your system before building NovaMind:

| Requirement         | Version / Notes                                       |
|---------------------|-------------------------------------------------------|
| **Ubuntu**          | 22.04 LTS (Jammy Jellyfish)                           |
| **ROS 2**           | Humble Hawksbill — desktop-full install recommended    |
| **Gazebo**          | Garden (or Ignition Fortress via `ros_gz` bridge)      |
| **Python**          | 3.10.x (system default on Ubuntu 22.04)               |
| **Redis**           | 7.0+ — `sudo apt install redis-server`                |
| **pip**             | Latest — `python3 -m pip install --upgrade pip`        |
| **colcon**          | `sudo apt install python3-colcon-common-extensions`    |
| **rosdep**          | `sudo apt install python3-rosdep2`                     |
| **Audio driver**    | PulseAudio / PipeWire with a working microphone        |
| **GPU (optional)**  | NVIDIA GPU + CUDA 11.8+ for accelerated YOLO inference |
| **Groq API key**    | Free tier at [console.groq.com](https://console.groq.com) |

---

## 🚀 Installation

### 1. Create a ROS 2 workspace

```bash
mkdir -p ~/novamind_ws/src
cd ~/novamind_ws/src
```

### 2. Clone the repository

```bash
git clone https://github.com/your-org/novamind.git
cd novamind
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install ROS 2 dependencies via rosdep

```bash
cd ~/novamind_ws
sudo rosdep init   # skip if already initialized
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

### 5. Build the workspace

```bash
cd ~/novamind_ws
colcon build --packages-select novamind --symlink-install
```

### 6. Source the workspace

```bash
source ~/novamind_ws/install/setup.bash
```

> **Tip:** Add the source command to your `~/.bashrc` for persistence:
> ```bash
> echo "source ~/novamind_ws/install/setup.bash" >> ~/.bashrc
> ```

---

## 🔑 Environment Variables

| Variable         | Description                              | Required |
|------------------|------------------------------------------|----------|
| `GROQ_API_KEY`   | API key for Groq LLM inference           | ✅ Yes    |

Set it before launching:

```bash
export GROQ_API_KEY="gsk_your_api_key_here"
```

Or add to your shell profile:

```bash
echo 'export GROQ_API_KEY="gsk_your_api_key_here"' >> ~/.bashrc
source ~/.bashrc
```

---

## ▶️ How to Run

### Full System (Simulation + AI Stack + Dashboard)

```bash
ros2 launch novamind full_system.launch.py
```

This launches Gazebo Garden with the Go2 model, all perception and navigation nodes, the LLM reasoning pipeline, and the Streamlit dashboard.

### Simulation Only (Gazebo + Nav2)

```bash
ros2 launch novamind sim_only.launch.py
```

Brings up the Gazebo world, robot URDF, SLAM Toolbox, and Nav2 — without the AI voice/LLM stack. Useful for testing navigation in isolation.

### AI Stack Only (Voice + LLM + Safety)

```bash
ros2 launch novamind ai_stack.launch.py
```

Runs the voice input, LLM reasoning, safety validator, and state manager nodes. Expects an already-running Nav2 stack to accept goals.

---

## 🎙️ Demo Commands

Once the full system is running, try these voice commands:

```text
1. "Go to the kitchen and wait there."
2. "Patrol the warehouse perimeter, avoid zone B."
3. "Navigate to coordinates 3.5, -2.0 and scan for obstacles."
4. "Return to the charging station immediately."
5. "Explore the unknown area to the north and report what you see."
```

The system will:
- Transcribe your speech via Whisper
- Parse intent and generate waypoints with the LLM
- Validate each goal against geofence, obstacles, and battery constraints
- Execute the mission through Nav2
- Log results to semantic memory and the Streamlit dashboard

---

## 📁 Project Structure

```
novamind/
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies (pinned)
├── setup.py                           # ROS 2 ament_python package setup
├── package.xml                        # ROS 2 package manifest
│
├── novamind/                          # Python package (ROS 2 nodes)
│   ├── __init__.py                    # Package init
│   ├── voice_input_node.py            # Whisper-based speech-to-text node
│   ├── llm_reasoning_node.py          # Groq/Llama 3.3 reasoning & planning
│   ├── safety_validator_node.py       # Geofence, obstacle, battery checks
│   ├── nav_executor_node.py           # Nav2 Simple Commander integration
│   ├── sensor_fusion_node.py          # LiDAR + Camera + IMU fusion & YOLO
│   ├── state_manager_node.py          # Redis-backed robot state management
│   └── dashboard_node.py             # Streamlit telemetry dashboard
│
├── msg/                               # Custom ROS 2 message definitions
│   └── RobotState.msg                 # Comprehensive robot state message
│
├── srv/                               # Custom ROS 2 service definitions
│   └── GetState.srv                   # State query service
│
├── launch/                            # ROS 2 launch files
│   ├── full_system.launch.py          # Complete system launch
│   ├── sim_only.launch.py             # Simulation-only launch
│   └── ai_stack.launch.py            # AI pipeline launch
│
├── config/                            # Configuration files
│   ├── nav2_params.yaml               # Nav2 stack parameters
│   ├── slam_params.yaml               # SLAM Toolbox parameters
│   ├── safety_zones.yaml              # Geofence and exclusion zones
│   └── llm_config.yaml               # LLM prompt templates & settings
│
├── urdf/                              # Robot description files
│   └── go2.urdf.xacro                # Unitree Go2 URDF model
│
├── worlds/                            # Gazebo simulation worlds
│   └── warehouse.sdf                 # Default warehouse environment
│
└── tests/                             # Unit and integration tests
    ├── test_voice_input.py
    ├── test_llm_reasoning.py
    ├── test_safety_validator.py
    ├── test_nav_executor.py
    └── test_state_manager.py
```

---

## 🎬 Demo Video

<!-- Replace the link below with your actual demo video -->

> 🎥 **Coming soon** — A full demonstration video showcasing NovaMind commanding the Unitree Go2 through a simulated warehouse environment using natural-language voice instructions.

<!--
[![NovaMind Demo](https://img.youtube.com/vi/YOUR_VIDEO_ID/maxresdefault.jpg)](https://www.youtube.com/watch?v=YOUR_VIDEO_ID)
-->

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2024 NovaMind Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

<div align="center">

**Built with ❤️ by the NovaMind Team**

*Empowering robots to understand human intent.*

</div>
]]>
