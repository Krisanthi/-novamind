# NovaMind — RobotState.msg
# Comprehensive robot state message used across the NovaMind pipeline.

std_msgs/Header header

# Current 6-DOF pose of the robot in the map frame
geometry_msgs/Pose pose

# Battery state (0.0 – 100.0)
float32 battery_percentage

# Active mission identifiers
string mission_id
string mission_status          # IDLE | PLANNING | NAVIGATING | PAUSED | COMPLETED | FAILED

# Detected obstacles within the safety radius (label strings from YOLO)
string[] obstacle_list

# Instantaneous velocities
float32 linear_velocity        # m/s
float32 angular_velocity       # rad/s

# Last voice command that was processed
string current_command

# Timestamp of the last accepted command
builtin_interfaces/Time last_command_time
