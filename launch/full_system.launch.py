"""
NovaMind Full System Launch File
================================
Launches the complete NovaMind ROS 2 stack:
  - Gazebo Garden (gz-sim) simulation with indoor_office world
  - Go2 robot entity spawn and bridge
  - Robot state publisher with xacro-processed URDF
  - SLAM Toolbox for mapping
  - Nav2 for autonomous navigation
  - RViz2 for visualization
  - All custom NovaMind AI nodes
  - ROS 2 bag recording of custom topics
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
    PythonExpression,
)
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # ---------------------------------------------------------------------------
    # Package shares
    # ---------------------------------------------------------------------------
    novamind_share = FindPackageShare('novamind')
    ros_gz_sim_share = FindPackageShare('ros_gz_sim')
    nav2_bringup_share = FindPackageShare('nav2_bringup')
    slam_toolbox_share = FindPackageShare('slam_toolbox')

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

    declare_rviz_config = DeclareLaunchArgument(
        'rviz_config',
        default_value=PathJoinSubstitution(
            [novamind_share, 'rviz', 'rviz2.rviz']
        ),
        description='Full path to RViz configuration file',
    )

    declare_nav2_params = DeclareLaunchArgument(
        'nav2_params',
        default_value=PathJoinSubstitution(
            [novamind_share, 'config', 'nav2_params.yaml']
        ),
        description='Full path to Nav2 parameter file',
    )

    declare_slam_params = DeclareLaunchArgument(
        'slam_params',
        default_value=PathJoinSubstitution(
            [novamind_share, 'config', 'slam_params.yaml']
        ),
        description='Full path to SLAM Toolbox parameter file',
    )

    declare_enable_rviz = DeclareLaunchArgument(
        'enable_rviz',
        default_value='true',
        description='Launch RViz2 visualization',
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
    world_file = LaunchConfiguration('world_file')
    urdf_file = LaunchConfiguration('urdf_file')
    rviz_config = LaunchConfiguration('rviz_config')
    nav2_params = LaunchConfiguration('nav2_params')
    slam_params = LaunchConfiguration('slam_params')
    enable_rviz = LaunchConfiguration('enable_rviz')
    groq_api_key = LaunchConfiguration('groq_api_key')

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
    # SLAM Toolbox
    # ---------------------------------------------------------------------------
    slam_toolbox_node = Node(
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        output='screen',
        parameters=[
            slam_params,
            {'use_sim_time': use_sim_time},
        ],
        remappings=[
            ('/scan', '/scan'),
        ],
    )

    # ---------------------------------------------------------------------------
    # Nav2 Bringup
    # ---------------------------------------------------------------------------
    nav2_bringup_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [nav2_bringup_share, 'launch', 'bringup_launch.py']
            )
        ),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': nav2_params,
            'autostart': 'true',
        }.items(),
    )

    # ---------------------------------------------------------------------------
    # RViz2 (conditional)
    # ---------------------------------------------------------------------------
    rviz2_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        condition=IfCondition(enable_rviz),
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # ---------------------------------------------------------------------------
    # NovaMind custom nodes (grouped under namespace)
    # ---------------------------------------------------------------------------
    novamind_ai_group = GroupAction(
        actions=[
            PushRosNamespace('novamind'),

            Node(
                package='novamind',
                executable='voice_input_node',
                name='voice_input',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'audio_device': 'default',
                    'language': 'en-US',
                    'sample_rate': 16000,
                }],
                remappings=[
                    ('voice_command', '/voice_command'),
                ],
            ),

            Node(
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
                }],
                remappings=[
                    ('voice_command', '/voice_command'),
                    ('action_plan', '/action_plan'),
                    ('scene_context', '/scene_context'),
                    ('robot_state', '/robot_state'),
                ],
            ),

            Node(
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
                }],
                remappings=[
                    ('action_plan', '/action_plan'),
                    ('validated_plan', '/validated_plan'),
                    ('safety_reject', '/safety_reject'),
                    ('scan', '/scan'),
                ],
            ),

            Node(
                package='novamind',
                executable='nav_executor_node',
                name='nav_executor',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'controller_frequency': 20.0,
                    'goal_tolerance_xy': 0.15,
                    'goal_tolerance_yaw': 0.1,
                }],
                remappings=[
                    ('validated_plan', '/validated_plan'),
                    ('cmd_vel', '/cmd_vel'),
                    ('odom', '/odom'),
                    ('execution_status', '/execution_status'),
                ],
            ),

            Node(
                package='novamind',
                executable='sensor_fusion_node',
                name='sensor_fusion',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'fusion_rate': 30.0,
                    'depth_scale': 0.001,
                    'voxel_size': 0.05,
                }],
                remappings=[
                    ('camera/image_raw', '/camera/image_raw'),
                    ('camera/depth', '/camera/depth'),
                    ('scan', '/scan'),
                    ('imu', '/imu'),
                    ('scene_context', '/scene_context'),
                ],
            ),

            Node(
                package='novamind',
                executable='state_manager_node',
                name='state_manager',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'state_publish_rate': 10.0,
                }],
                remappings=[
                    ('odom', '/odom'),
                    ('execution_status', '/execution_status'),
                    ('robot_state', '/robot_state'),
                ],
            ),
        ]
    )

    # ---------------------------------------------------------------------------
    # ROS 2 bag recording of all custom NovaMind topics
    # ---------------------------------------------------------------------------
    rosbag_record = ExecuteProcess(
        cmd=[
            'ros2', 'bag', 'record',
            '--output', 'novamind_recording',
            '--compression-mode', 'file',
            '--compression-format', 'zstd',
            '/voice_command',
            '/action_plan',
            '/validated_plan',
            '/safety_reject',
            '/execution_status',
            '/scene_context',
            '/robot_state',
        ],
        output='screen',
        name='rosbag_record',
    )

    # ---------------------------------------------------------------------------
    # Event handler: shut down bag recording when Gazebo exits
    # ---------------------------------------------------------------------------
    shutdown_bag_on_gazebo_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_robot,
            on_exit=[
                ExecuteProcess(
                    cmd=['pkill', '-f', 'ros2.bag.record'],
                    output='screen',
                ),
            ],
        )
    )

    # ---------------------------------------------------------------------------
    # Assemble launch description
    # ---------------------------------------------------------------------------
    return LaunchDescription([
        # Declare arguments
        declare_use_sim_time,
        declare_world_file,
        declare_urdf_file,
        declare_rviz_config,
        declare_nav2_params,
        declare_slam_params,
        declare_enable_rviz,
        declare_groq_api_key,

        # Simulation layer
        gazebo_launch,
        TimerAction(period=5.0, actions=[spawn_robot]),
        TimerAction(period=6.0, actions=[gz_bridge]),

        # Robot description
        robot_state_publisher,
        joint_state_publisher,

        # SLAM & Navigation (delayed to allow sim to start)
        TimerAction(period=10.0, actions=[slam_toolbox_node]),
        TimerAction(period=12.0, actions=[nav2_bringup_launch]),

        # Visualization
        rviz2_node,

        # NovaMind AI stack (delayed to allow nav stack to initialize)
        TimerAction(period=15.0, actions=[novamind_ai_group]),

        # Bag recording
        TimerAction(period=16.0, actions=[rosbag_record]),

        # Lifecycle event handlers
        shutdown_bag_on_gazebo_exit,
    ])
