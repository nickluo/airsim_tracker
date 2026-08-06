"""Radar relay only. Launch alongside `launch.py` (vision) for the full relay-guidance stack.

    ros2 launch airsim_tracker radar_launch.py
    ros2 launch airsim_tracker launch.py
    ros2 launch drone_interceptor launch_relative_imm_ukf.py use_radar:=True
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument('radar_rate', default_value='10.0',
                              description='Radar report rate (Hz).'),
        DeclareLaunchArgument('pos_noise_std', default_value='2.0',
                              description='Constant position 1-sigma per axis (m).'),
        DeclareLaunchArgument('range_noise_frac', default_value='0.005',
                              description='Extra position 1-sigma as a fraction of slant range.'),
        DeclareLaunchArgument('pos_noise_max', default_value='5.0',
                              description='Cap on the total position 1-sigma (m).'),
        DeclareLaunchArgument('vel_noise_std', default_value='0.5',
                              description='Velocity 1-sigma per axis (m/s).'),
        DeclareLaunchArgument('delay_min', default_value='0.05',
                              description='Minimum report latency (s).'),
        DeclareLaunchArgument('delay_max', default_value='0.10',
                              description='Maximum report latency (s).'),
        DeclareLaunchArgument('target_vehicle', default_value='TargetDrone'),
        DeclareLaunchArgument('interceptor_vehicle', default_value='Copter'),
        DeclareLaunchArgument('require_trigger', default_value='True',
                              description='Start/stop the radar with /fpv/tracker_trigger ON/OFF; '
                                          'False = free-running.'),
    ]

    radar_node = Node(
        package='airsim_tracker',
        executable='radar_relay_node',
        name='radar_relay_node',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'radar.rate': LaunchConfiguration('radar_rate'),
            'radar.pos_noise_std': LaunchConfiguration('pos_noise_std'),
            'radar.range_noise_frac': LaunchConfiguration('range_noise_frac'),
            'radar.pos_noise_max': LaunchConfiguration('pos_noise_max'),
            'radar.vel_noise_std': LaunchConfiguration('vel_noise_std'),
            'radar.delay_min': LaunchConfiguration('delay_min'),
            'radar.delay_max': LaunchConfiguration('delay_max'),
            'radar.target_vehicle': LaunchConfiguration('target_vehicle'),
            'radar.interceptor_vehicle': LaunchConfiguration('interceptor_vehicle'),
            'radar.require_trigger': LaunchConfiguration('require_trigger'),
        }]
    )

    return LaunchDescription(args + [radar_node])
