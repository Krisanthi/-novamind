"""
NovaMind AI Stack Launch File
==============================
Launches only the NovaMind AI / autonomy nodes.
Assumes the simulation (Gazebo + robot + bridge) is ALREADY running.

Includes:
  - voice_input_node      – speech-to-text voice command capture
  - llm_reasoning_node    – Groq LLM-powered action planning
  - safety_validator_node – runtime safety checks on plans
  - nav_executor_node     – translates plans to nav commands
  - sensor_fusion_node    – multi-sensor scene understanding
  - state_manager_node    – robot state aggregation & publishing
"""

import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    RegisterEventHandler,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # ---------------------------------------------------------------------------
    # Package share
    # ---------------------------------------------------------------------------
    novamind_share = FindPackageShare('novamind')

    # ---------------------------------------------------------------------------
    # Launch arguments
    # ---------------------------------------------------------------------------
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock if true',
    )

    declare_groq_api_key = DeclareLaunchArgument(
        'groq_api_key',
        default_value='',
        description='Groq API key for LLM reasoning node',
    )

    # ---------------------------------------------------------------------------
    # Substitutions
    # ---------------------------------------------------------------------------
    use_sim_time = LaunchConfiguration('use_sim_time')
    groq_api_key = LaunchConfiguration('groq_api_key')

    # ---------------------------------------------------------------------------
    # Voice input node
    # ---------------------------------------------------------------------------
    voice_input_node = Node(
        package='novamind',
        executable='voice_input_node',
        name='voice_input',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'audio_device': 'default',
            'language': 'en-US',
            'sample_rate': 16000,
            'silence_threshold': 500,
            'silence_duration': 1.5,
            'vad_enabled': True,
        }],
        remappings=[
            ('voice_command', '/voice_command'),
        ],
    )

    # ---------------------------------------------------------------------------
    # LLM reasoning node
    # ---------------------------------------------------------------------------
    llm_reasoning_node = Node(
        package='novamind',
        executable='llm_reasoning_node',
        name='llm_reasoning',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'groq_api_key': groq_api_key,
            'model_name': 'llama-3.3-70b-versatile',
            'max_tokens': 1024,
            'temperature': 0.3,
            'system_prompt_file': PathJoinSubstitution(
                [novamind_share, 'config', 'system_prompt.txt']
            ),
            'retry_attempts': 3,
            'retry_delay': 1.0,
        }],
        remappings=[
            ('voice_command', '/voice_command'),
            ('action_plan', '/action_plan'),
            ('scene_context', '/scene_context'),
            ('robot_state', '/robot_state'),
        ],
    )

    # ---------------------------------------------------------------------------
    # Safety validator node
    # ---------------------------------------------------------------------------
    safety_validator_node = Node(
        package='novamind',
        executable='safety_validator_node',
        name='safety_validator',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'max_linear_velocity': 1.5,
            'max_angular_velocity': 2.0,
            'min_obstacle_distance': 0.3,
            'restricted_zones_file': PathJoinSubstitution(
                [novamind_share, 'config', 'restricted_zones.yaml']
            ),
            'emergency_stop_decel': 5.0,
            'safety_check_rate': 20.0,
        }],
        remappings=[
            ('action_plan', '/action_plan'),
            ('validated_plan', '/validated_plan'),
            ('safety_reject', '/safety_reject'),
            ('scan', '/scan'),
            ('odom', '/odom'),
        ],
    )

    # ---------------------------------------------------------------------------
    # Navigation executor node
    # ---------------------------------------------------------------------------
    nav_executor_node = Node(
        package='novamind',
        executable='nav_executor_node',
        name='nav_executor',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'controller_frequency': 20.0,
            'goal_tolerance_xy': 0.15,
            'goal_tolerance_yaw': 0.1,
            'max_execution_time': 120.0,
            'use_nav2_action': True,
        }],
        remappings=[
            ('validated_plan', '/validated_plan'),
            ('cmd_vel', '/cmd_vel'),
            ('odom', '/odom'),
            ('execution_status', '/execution_status'),
        ],
    )

    # ---------------------------------------------------------------------------
    # Sensor fusion node
    # ---------------------------------------------------------------------------
    sensor_fusion_node = Node(
        package='novamind',
        executable='sensor_fusion_node',
        name='sensor_fusion',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'fusion_rate': 30.0,
            'depth_scale': 0.001,
            'voxel_size': 0.05,
            'object_detection_enabled': True,
            'detection_confidence_threshold': 0.6,
            'point_cloud_enabled': True,
        }],
        remappings=[
            ('camera/image_raw', '/camera/image_raw'),
            ('camera/depth', '/camera/depth'),
            ('scan', '/scan'),
            ('imu', '/imu'),
            ('scene_context', '/scene_context'),
        ],
    )

    # ---------------------------------------------------------------------------
    # State manager node
    # ---------------------------------------------------------------------------
    state_manager_node = Node(
        package='novamind',
        executable='state_manager_node',
        name='state_manager',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'state_publish_rate': 10.0,
            'heartbeat_timeout': 5.0,
            'battery_low_threshold': 20.0,
            'enable_diagnostics': True,
        }],
        remappings=[
            ('odom', '/odom'),
            ('execution_status', '/execution_status'),
            ('robot_state', '/robot_state'),
            ('voice_command', '/voice_command'),
            ('action_plan', '/action_plan'),
            ('validated_plan', '/validated_plan'),
            ('safety_reject', '/safety_reject'),
        ],
    )

    # ---------------------------------------------------------------------------
    # Group all AI nodes under the novamind namespace
    # ---------------------------------------------------------------------------
    novamind_ai_group = GroupAction(
        actions=[
            PushRosNamespace('novamind'),
            voice_input_node,
            llm_reasoning_node,
            safety_validator_node,
            nav_executor_node,
            sensor_fusion_node,
            state_manager_node,
        ]
    )

    # ---------------------------------------------------------------------------
    # Assemble launch description
    # ---------------------------------------------------------------------------
    return LaunchDescription([
        # Declare arguments
        declare_use_sim_time,
        declare_groq_api_key,

        # NovaMind AI nodes
        novamind_ai_group,
    ])
