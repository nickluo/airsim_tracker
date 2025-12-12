#!/bin/bash

# AirSim Tracker Usage Examples

echo "AirSim Tracker - Usage Examples"
echo "================================="

# Source the ROS2 environment
source install/setup.bash

echo ""
echo "Available tracking modes:"
echo "1. CSRT Tracker (lightweight, fast)"
echo "2. PyTracking DIMP18 (accurate, medium resource usage)"  
echo "3. PyTracking PrDiMP18 (most accurate, high resource usage)"
echo ""

read -p "Choose tracking mode (1-3): " mode

case $mode in
    1)
        echo "Starting with CSRT Tracker..."
        ros2 launch airsim_tracker tracker_launch.py \
            tracker_type:=csrt
        ;;
    2)
        echo "Starting with PyTracking DIMP18..."
        ros2 launch airsim_tracker tracker_launch.py \
            tracker_type:=pytracking \
            pytracking_name:=dimp \
            pytracking_param:=dimp18
        ;;
    3)
        echo "Starting with PyTracking PrDiMP18..."
        ros2 launch airsim_tracker tracker_launch.py \
            tracker_type:=pytracking \
            pytracking_name:=dimp \
            pytracking_param:=prdimp18
        ;;
    *)
        echo "Invalid selection. Using default CSRT tracker..."
        ros2 launch airsim_tracker tracker_launch.py \
            tracker_type:=csrt
        ;;
esac
