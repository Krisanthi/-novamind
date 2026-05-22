"""ROS 2 ament_python package setup for NovaMind."""

import os
from glob import glob

from setuptools import find_packages, setup

PACKAGE_NAME = "novamind"
VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Read pinned dependencies from requirements.txt
# ---------------------------------------------------------------------------
requirements_path = os.path.join(os.path.dirname(__file__), "requirements.txt")
install_requires = []
if os.path.isfile(requirements_path):
    with open(requirements_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                install_requires.append(line)

setup(
    name=PACKAGE_NAME,
    version=VERSION,
    packages=find_packages(exclude=["tests"]),
    # -----------------------------------------------------------------
    # Data files installed into the share directory for ROS 2 discovery
    # -----------------------------------------------------------------
    data_files=[
        # Package index marker
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE_NAME}"]),
        # Package manifest
        (f"share/{PACKAGE_NAME}", ["package.xml"]),
        # Launch files
        (
            f"share/{PACKAGE_NAME}/launch",
            glob(os.path.join("launch", "*.launch.py")),
        ),
        # Configuration files
        (
            f"share/{PACKAGE_NAME}/config",
            glob(os.path.join("config", "*.yaml"))
            + glob(os.path.join("config", "*.rviz")),
        ),
        # URDF / Xacro robot descriptions
        (
            f"share/{PACKAGE_NAME}/urdf",
            glob(os.path.join("urdf", "*")),
        ),
        # Gazebo simulation worlds
        (
            f"share/{PACKAGE_NAME}/worlds",
            glob(os.path.join("worlds", "*")),
        ),
        # Custom message definitions
        (
            f"share/{PACKAGE_NAME}/msg",
            glob(os.path.join("msg", "*.msg")),
        ),
        # Custom service definitions
        (
            f"share/{PACKAGE_NAME}/srv",
            glob(os.path.join("srv", "*.srv")),
        ),
    ],
    install_requires=install_requires,
    zip_safe=True,
    maintainer="NovaMind Team",
    maintainer_email="team@novamind.dev",
    description="Voice-Commanded Autonomous Navigation Agent for Unitree Go2",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "voice_input = novamind.voice_input_node:main",
            "llm_reasoning = novamind.llm_reasoning_node:main",
            "safety_validator = novamind.safety_validator_node:main",
            "nav_executor = novamind.nav_executor_node:main",
            "sensor_fusion = novamind.sensor_fusion_node:main",
            "state_manager = novamind.state_manager_node:main",
            "dashboard = novamind.dashboard_node:main",
        ],
    },
)
