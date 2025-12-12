#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    """Generate launch description with configurable tracker parameters."""
    
    airsim_emu_tracker_node = Node(
        package='airsim_tracker',
        executable='airsim_emu_tracker_node',
        name='airsim_emu_tracker_node',
        output='screen'
    )

    return LaunchDescription([
        airsim_emu_tracker_node
    ])
