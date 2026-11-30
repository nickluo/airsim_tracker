"""What publish_detections publishes: the box and the line of sight, and no camera pose with them.

The real tracker sends no camera pose with its boxes, so the AirSim tracker does not either
(until 2026-11-30 it published the image's true capture pose on /fpv/bbox_camera_pose): the
interceptor de-rotates every box with the /fpv/gimbal stream, in AirSim as on the vehicle. The
capture pose is a path the vehicle never takes; on the collision-free pass the two paths were
not found to differ (within 0.02 m, 10 flights each, 2026-11-30)."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from airsim_tracker.target_los import TargetLosEstimator

SOURCE = Path(__file__).parents[1] / "airsim_tracker/airsim_tracker_node.py"
ROTATION = Rotation.from_euler("xzy", [20.0, -35.0, 7.0], degrees=True).as_matrix()
BOX = (10.0, 20.0, 30.0, 40.0)   # x, y, w, h: centre (25, 40)


def load_publish_detections():
    """Extract publish_detections from the node source without importing the GPU pipeline. The
    namespace holds exactly the ROS message classes the method needs - so the tests fail, one
    each, when ROS 2 is not on sys.path, and a pose publish (an Imu) cannot go unnoticed."""
    from geometry_msgs.msg import TwistStamped
    from vision_msgs.msg import BoundingBox2D, Detection2D
    tree = ast.parse(SOURCE.read_text())
    node_class = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "AirSimTrackerNode")
    method = next(item for item in node_class.body if isinstance(item, ast.FunctionDef) and item.name == "publish_detections")
    namespace = {"Detection2D": Detection2D, "BoundingBox2D": BoundingBox2D, "TwistStamped": TwistStamped}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["publish_detections"]


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class Tracker:
    """Every publisher AirSimTrackerNode::publish_detections writes to."""

    def __init__(self):
        self._publish = load_publish_detections()
        self.last_detection_stamp_ns = 0
        self.detection_publisher = Publisher()
        self.los_publisher = Publisher()
        self.los_estimator = TargetLosEstimator(600.0, (768, 480))
        self.errors = []

    def publish_detections(self, box, timestamp=None, camera_rotation=None, reanchored=False):
        self._publish(self, box, timestamp, camera_rotation, reanchored)

    def get_logger(self):
        return SimpleNamespace(debug=lambda *args, **kwargs: None,
                               warning=lambda *args, **kwargs: None,
                               error=lambda *args, **kwargs: self.errors.append(args[0]))


def stamp(sec, nanosec=0):
    return SimpleNamespace(sec=int(sec), nanosec=int(nanosec))


def test_no_camera_pose_goes_with_the_boxes():
    # nothing in the node class names the topic or keeps such a publisher
    tree = ast.parse(SOURCE.read_text())
    node_class = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "AirSimTrackerNode")
    assert not any(isinstance(node, ast.Attribute) and node.attr == "bbox_pose_publisher" for node in ast.walk(node_class))
    assert not any(isinstance(node, ast.Constant) and node.value == "/fpv/bbox_camera_pose" for node in ast.walk(node_class))
    # and the method runs without an Imu class and without such a publisher (any publish to
    # one would raise AttributeError here, in this test and the two below)
    tracker = Tracker()
    tracker.publish_detections(BOX, stamp(100, 500000000), ROTATION)
    assert len(tracker.detection_publisher.messages) == 1


def test_a_stamp_that_does_not_increase_publishes_nothing():
    tracker = Tracker()
    tracker.publish_detections(BOX, stamp(100), ROTATION)
    tracker.publish_detections(BOX, stamp(100), ROTATION)                  # repeated
    tracker.publish_detections(BOX, stamp(99), ROTATION)                   # out of order
    assert len(tracker.detection_publisher.messages) == 1
    assert len(tracker.los_publisher.messages) == 1


def test_no_line_of_sight_without_a_camera_rotation():
    tracker = Tracker()
    tracker.publish_detections(None, stamp(100), ROTATION)                 # no box this frame
    tracker.publish_detections(BOX, stamp(100, 100000000))                 # box, but no camera rotation
    assert [detection.header.frame_id for detection in tracker.detection_publisher.messages] == ["", "camera_frame"]
    assert all(los.header.frame_id == "" for los in tracker.los_publisher.messages)
    assert tracker.errors and "camera rotation" in tracker.errors[0]
    assert tracker.los_estimator.previous is None


def test_a_reanchored_box_is_marked_and_restarts_the_rate():
    # The tracker re-anchors its box on its detector (YOLO pull-back): the box jump is not target
    # motion. The node restarts its own LOS rate for that box, and marks it so that apm_bridge -
    # which derives the gimbal's target LOS from the box itself (it no longer subscribes to
    # /fpv/target_los) - restarts its rate filter too.
    tracker = Tracker()
    tracker.publish_detections((10.0, 20.0, 30.0, 40.0), stamp(100), ROTATION)            # centre (25, 40)
    tracker.publish_detections((30.0, 20.0, 30.0, 40.0), stamp(100, 33000000), ROTATION)  # moving right
    moving = tracker.los_publisher.messages[-1]
    assert moving.header.frame_id == "camera_flu" and moving.twist.angular.z != 0.0
    assert tracker.detection_publisher.messages[-1].id == ""
    tracker.publish_detections((90.0, 60.0, 30.0, 40.0), stamp(100, 66000000), ROTATION, reanchored=True)
    assert tracker.detection_publisher.messages[-1].id == "reanchored"
    restarted = tracker.los_publisher.messages[-1]
    assert restarted.header.frame_id == "camera_flu"
    assert restarted.twist.angular.y == restarted.twist.angular.z == 0.0
    tracker.publish_detections((92.0, 60.0, 30.0, 40.0), stamp(100, 99000000), ROTATION)
    assert tracker.detection_publisher.messages[-1].id == ""
    assert tracker.los_publisher.messages[-1].twist.angular.z != 0.0     # the rate is being estimated again
