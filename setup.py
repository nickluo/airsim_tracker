from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'airsim_tracker'

# Find all packages including subpackages
packages = find_packages()

setup(
    name=package_name,
    version='0.0.1',
    packages=packages,
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'models'), glob('models/*.engine')),
        (os.path.join('share', package_name, 'models'), glob('models/*.pth')),
        (os.path.join('share', package_name, 'models'), glob('models/*.pth.tar')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='A ROS2 package to track objects in AirSim using YOLOv8 detection with CSRT or PyTracking algorithms and Kalman filtering.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'airsim_emu_tracker_node = airsim_tracker.airsim_emu_tracker_node:main',
            'airsim_replay_tracker_node = airsim_tracker.replay_tracker_node:main',
            'airsim_tracker_node = airsim_tracker.airsim_tracker_node:main',
            'radar_relay_node = airsim_tracker.radar_relay_node:main',
        ],
    },
)
