#!/bin/bash

# Exit if any command fails
set -e

# Build the ROS 2 workspace
colcon build

# Source the setup script
source install/setup.bash

# Run your ROS 2 node
ros2 run follow follow
# ros2 run camera_follow camera_follow
# ros2 run mcts_planner mcts_ros
# ros2 run turtlebot3_dqn turtlebot3_dqn
# ros2 run multi_agent_rl marl