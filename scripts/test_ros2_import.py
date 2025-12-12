#!/usr/bin/env python3

import sys
import os

# Test PyTracking import in ROS2 environment
def test_pytracking_import():
    print("Testing PyTracking import in ROS2 environment...")
    print("-" * 50)
    
    try:
        # Method 1: Try to find airsim_tracker module
        import airsim_tracker
        print(f"✓ airsim_tracker module found at: {airsim_tracker.__path__}")
        
        # Find the actual file location
        module_file = airsim_tracker.__path__[0]
        print(f"✓ Module path: {module_file}")
        
        # Add to Python path
        if module_file not in sys.path:
            sys.path.insert(0, module_file)
            print(f"✓ Added to Python path: {module_file}")
        
        # Test pytracking import
        from pytracking.evaluation import Tracker
        print("✓ PyTracking import successful!")
        
        # Test tracker creation
        tracker = Tracker('dimp', 'dimp18')
        print("✓ Tracker creation successful!")
        
        return True
        
    except Exception as e:
        print(f"✗ Import failed: {e}")
        print("\nDebugging information:")
        print("Python path:")
        for i, p in enumerate(sys.path):
            if 'airsim' in p.lower():
                print(f"  {i}: {p}")
        return False

if __name__ == '__main__':
    success = test_pytracking_import()
    sys.exit(0 if success else 1)
