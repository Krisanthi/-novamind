"""
NovaMind Simulation-Only Launch File
=====================================
Launches Gazebo simulation with the Go2 robot for testing and teleoperation.
Does NOT start the NovaMind AI stack, SLAM, or Nav2.

Includes:
  - Gazebo Garden (gz-sim) with configurable world
  - Go2 robot entity spawn and topic bridge
  - Robot state publisher with xacro-processed URDF
  - Joint state publisher
  - Optional RViz2 visualization
  - Teleop keyboard node for manual control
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
    # Package shares
    # ---------------------------------------------------------------------------
    novamind_share = FindPackageShare('novamind')
    ros_gz_sim_share = FindPackageShare('ros_gz_sim')

    # ---------------------------------------------------------------------------
    # Launch arguments
    # ---------------------------------------------------------------------------
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock if true',
    )

    declare_world_file = DeclareLaunchArgument(
        'world_file',
        default_value=PathJoinSubstitution(
            [novamind_share, 'worlds', 'indoor_office.world']
        ),
        description='Full path to the Gazebo world file',
    )

    declare_urdf_file = DeclareLaunchArgument(
        'urdf_file',
        default_value=PathJoinSubstitution(
            [novamind_share, 'urdf', 'go2.urdf.xacro']
        ),
        description='Full path to the robot URDF / xacro file',
    )

    declare_enable_rviz = DeclareLaunchArgument(
        'enable_rviz',
        default_value='true',
        description='Launch RViz2 visualization',
    )

    # ---------------------------------------------------------------------------
    # Substitutions
    # ---------------------------------------------------------------------------
    use_sim_time = LaunchConfiguration('use_sim_time')
    world_file = LaunchConfiguration('world_file')
    urdf_file = LaunchConfiguration('urdf_file')
    enable_rviz = LaunchConfiguration('enable_rviz')

    # Process xacro → URDF
    robot_description_content = Command([
        FindExecutable(name='xacro'), ' ', urdf_file,
        ' use_sim_time:=', use_sim_time,
    ])

    # ---------------------------------------------------------------------------
    # Gazebo Garden (gz-sim)
    # ---------------------------------------------------------------------------
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [ros_gz_sim_share, 'launch', 'gz_sim.launch.py']
            )
        ),
        launch_arguments={
            'gz_args': ['-r -v 4 ', world_file],
            'on_exit_shutdown': 'true',
        }.items(),
    )

    # ---------------------------------------------------------------------------
    # Spawn Go2 robot entity in Gazebo
    # ---------------------------------------------------------------------------
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_go2',
        output='screen',
        arguments=[
            '-name', 'go2',
            '-topic', 'robot_description',
            '-x', '0.0',
            '-y', '0.0',
            '-z', '0.5',
        ],
    )

    # ---------------------------------------------------------------------------
    # ros_gz_bridge – bridge Gazebo ↔ ROS 2 topics
    # ---------------------------------------------------------------------------
    gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ros_gz_bridge',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=[
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/depth@sensor_msgs/msg/Image[gz.msgs.Image',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        ],
    )

    # ---------------------------------------------------------------------------
    # Robot state publisher
    # ---------------------------------------------------------------------------
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'robot_description': robot_description_content,
        }],
    )

    # ---------------------------------------------------------------------------
    # Joint state publisher
    # ---------------------------------------------------------------------------
    joint_state_publisher = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # ---------------------------------------------------------------------------
    # RViz2 (conditional)
    # ---------------------------------------------------------------------------
    rviz_config_path = PathJoinSubstitution(
        [novamind_share, 'rviz', 'rviz2.rviz']
    )

    rviz2_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        condition=IfCondition(enable_rviz),
        arguments=['-d', rviz_config_path],
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # ---------------------------------------------------------------------------
    # Teleop keyboard for manual control
    # ---------------------------------------------------------------------------
    teleop_keyboard = Node(
        package='teleop_twist_keyboard',
        executable='teleop_twist_keyboard',
        name='teleop_keyboard',
        output='screen',
        prefix='xterm -e',
        parameters=[{'use_sim_time': use_sim_time}],
        remappings=[
            ('cmd_vel', '/cmd_vel'),
        ],
    )

    # ---------------------------------------------------------------------------
    # Assemble launch description
    # ---------------------------------------------------------------------------
    return LaunchDescription([
        # Declare arguments
        declare_use_sim_time,
        declare_world_file,
        declare_urdf_file,
        declare_enable_rviz,

        # Simulation layer
        gazebo_launch,
        TimerAction(period=5.0, actions=[spawn_robot]),
        TimerAction(period=6.0, actions=[gz_bridge]),

        # Robot description
        robot_state_publisher,
        joint_state_publisher,

        # Visualization
        rviz2_node,

        # Teleop (delayed to allow sim to initialize)
        TimerAction(period=8.0, actions=[teleop_keyboard]),
    ])
