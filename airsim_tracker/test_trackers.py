#!/usr/bin/env python3
"""
Test script to check PyTracking availability and models
"""

import os
import sys

# Add the package path
env_path = os.path.join(os.path.dirname(__file__), '..')
if env_path not in sys.path:
    sys.path.append(env_path)

def test_pytracking_import():
    """Test if PyTracking can be imported"""
    try:
        from pytracking.evaluation import Tracker
        print("✓ PyTracking import successful")
        return True
    except ImportError as e:
        print(f"✗ PyTracking import failed: {e}")
        return False

def test_tracker_creation(tracker_name='dimp', tracker_param='dimp18'):
    """Test if a tracker can be created"""
    try:
        from pytracking.evaluation import Tracker
        tracker = Tracker(tracker_name, tracker_param)
        params = tracker.get_parameters()
        pytracker = tracker.create_tracker(params)
        print(f"✓ {tracker_name}_{tracker_param} tracker creation successful")
        
        # Test feature initialization
        if hasattr(pytracker, 'initialize_features'):
            pytracker.initialize_features()
            print("✓ Feature initialization successful")
        
        return True
    except Exception as e:
        print(f"✗ {tracker_name}_{tracker_param} tracker creation failed: {e}")
        return False

def test_model_files():
    """Check if model files exist"""
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    models = ['dimp18.pth', 'prdimp18.pth.tar']
    
    for model in models:
        model_path = os.path.join(model_dir, model)
        if os.path.exists(model_path):
            print(f"✓ Model found: {model}")
        else:
            print(f"✗ Model missing: {model}")

def test_opencv_trackers():
    """Test OpenCV trackers"""
    try:
        import cv2
        tracker = cv2.TrackerCSRT_create()
        print("✓ OpenCV CSRT tracker available")
        return True
    except Exception as e:
        print(f"✗ OpenCV CSRT tracker failed: {e}")
        return False

def main():
    print("AirSim Tracker Compatibility Test")
    print("=" * 40)
    
    print("\n1. Testing OpenCV trackers:")
    test_opencv_trackers()
    
    print("\n2. Testing PyTracking import:")
    pytracking_available = test_pytracking_import()
    
    if pytracking_available:
        print("\n3. Testing tracker creation:")
        test_tracker_creation('dimp', 'dimp18')
        test_tracker_creation('dimp', 'prdimp18')
        
        print("\n4. Checking model files:")
        test_model_files()
    
    print("\n" + "=" * 40)
    if pytracking_available:
        print("✓ Both CSRT and PyTracking are available!")
        print("\nYou can use:")
        print("  tracker_type:=csrt (lightweight)")
        print("  tracker_type:=pytracking (more accurate)")
    else:
        print("⚠ Only CSRT tracker is available.")
        print("PyTracking will fall back to CSRT if unavailable.")

if __name__ == '__main__':
    main()
