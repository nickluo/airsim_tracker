import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from airsim_tracker.target_los import TargetLosEstimator


def pixel(ray, focal=600.0):
    return (768 - focal * ray[1] / ray[0], 480 - focal * ray[2] / ray[0])


def test_angles_and_signs():
    estimator = TargetLosEstimator(600.0, (768, 480))
    angles, rates = estimator.update((828, 540), 1.0, np.eye(3))
    assert angles[0] == pytest.approx(math.atan2(.1, math.hypot(1, -.1)))
    assert angles[1] == pytest.approx(math.atan2(-.1, 1))
    assert rates == pytest.approx([0, 0])


def test_stationary_world_target_with_combined_camera_motion():
    estimator = TargetLosEstimator(600.0, (768, 480), rate_tau=0)
    world_ray = np.array([1.0, .15, -.2])
    for index in range(60):
        rotation = Rotation.from_euler(
            'ZYX', [.2 * math.sin(index * .1), .3 * math.cos(index * .1), index * .02]).as_matrix()
        ray = rotation.T @ world_ray
        _, rates = estimator.update(pixel(ray), 1.0 + index / 30, rotation)
        assert rates == pytest.approx([0, 0], abs=1e-11)


def test_moving_target_and_rotating_camera():
    estimator = TargetLosEstimator(600.0, (768, 480), rate_tau=0)
    yaw_rate, pitch_rate = .2, -.1
    previous_world_ray = None
    for index in range(50):
        time = index * .02
        yaw, pitch = yaw_rate * time, pitch_rate * time
        world_ray = np.array([math.cos(pitch) * math.cos(yaw),
                              math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])
        rotation = Rotation.from_euler('ZYX', [-.1 * time, .15 * time, .2 * time]).as_matrix()
        angles, rates = estimator.update(pixel(rotation.T @ world_ray), 1 + time, rotation)
        if previous_world_ray is not None:
            old = rotation.T @ previous_world_ray
            old_angles = [math.atan2(-old[2], math.hypot(old[0], old[1])), math.atan2(old[1], old[0])]
            assert rates == pytest.approx((angles - old_angles) / .02, abs=1e-10)
        previous_world_ray = world_ray


def test_filter_gap_loss_reset_and_invalid_samples():
    estimator = TargetLosEstimator(600.0, (768, 480), rate_tau=.12)
    estimator.update((768, 480), 1.0, np.eye(3))
    _, rates = estimator.update((708, 480), 1.1, np.eye(3))
    raw = math.atan(.1) / .1
    assert 0 < rates[1] < raw
    _, rates = estimator.update((648, 480), 2.0, np.eye(3))
    assert rates == pytest.approx([0, 0])
    with pytest.raises(ValueError, match="increase"):
        estimator.update((648, 480), 2.0, np.eye(3))
    with pytest.raises(ValueError, match="Invalid"):
        estimator.update((float("nan"), 480), 2.1, np.eye(3))
    with pytest.raises(ValueError, match="Invalid"):
        estimator.update((768, 480), 2.1, np.eye(3) * 2)
    estimator.reset()
    _, rates = estimator.update((648, 480), .5, np.eye(3))
    assert rates == pytest.approx([0, 0])


def test_kalman_and_los_preserve_stationary_world_ray():
    from airsim_tracker.kalman_filter import KalmanFilter

    kalman = KalmanFilter(600.0, (768, 480))
    estimator = TargetLosEstimator(600.0, (768, 480), rate_tau=0)
    world_ray = np.array([1.0, .1, -.15])
    for index in range(50):
        capture_time = 10 + index / 30
        capture_rotation = Rotation.from_euler('ZYX', [index * .003, index * -.002, index * .004]).as_matrix()
        center = pixel(capture_rotation.T @ world_ray)
        kalman.update((*center, 20, 20), capture_time, capture_rotation)
        publish_rotation = Rotation.from_euler('ZYX', [index * .003 + .001, index * -.002, index * .004]).as_matrix()
        predicted = kalman.predict_only(capture_time + .01, publish_rotation)
        _, rates = estimator.update(predicted[:2], capture_time + .01, publish_rotation)
        assert rates == pytest.approx([0, 0], abs=1e-4)


def test_emu_publishes_same_los_contract():
    import threading
    import time
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TwistStamped
    from vision_msgs.msg import Detection2D

    source = Path(__file__).parents[1] / "airsim_tracker/airsim_emu_tracker_node.py"
    tree = ast.parse(source.read_text())
    node_class = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "AirSimEmuTrackerNode")
    method = next(item for item in node_class.body if isinstance(item, ast.FunctionDef) and item.name == "control_callback")
    namespace = {"TwistStamped": TwistStamped, "Detection2D": Detection2D, "time": time}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    boxes, lines = [], []
    stamp = Time(sec=123)
    node = SimpleNamespace(
        odometry_received=True, image_received=True, is_visible=True,
        state_history=[(0, None, None, np.eye(3))], filter_lock=threading.Lock(),
        filter=SimpleNamespace(predict=lambda *args: (780.0, 490.0, 20.0, 20.0)),
        detection_pub=SimpleNamespace(publish=boxes.append), los_pub=SimpleNamespace(publish=lines.append),
        los_estimator=TargetLosEstimator(600.0, (768, 480)),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: stamp)),
        get_logger=lambda: SimpleNamespace(info=lambda text: None, warning=lambda text, **kwargs: pytest.fail(text)))
    namespace["control_callback"](node)
    assert len(boxes) == len(lines) == 1
    assert lines[0].header.stamp == boxes[0].header.stamp
    assert lines[0].header.frame_id == "camera_flu"
    node.is_visible = False
    namespace["control_callback"](node)
    assert len(boxes) == len(lines) == 2
    assert lines[-1].header.frame_id == ""


def test_paired_ros_messages_without_loading_gpu_pipeline():
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TwistStamped
    from vision_msgs.msg import Detection2D, BoundingBox2D

    source = Path(__file__).parents[1] / "airsim_tracker/airsim_tracker_node.py"
    tree = ast.parse(source.read_text())
    node_class = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "AirSimTrackerNode")
    method = next(item for item in node_class.body if isinstance(item, ast.FunctionDef) and item.name == "publish_detections")
    namespace = {"TwistStamped": TwistStamped, "Detection2D": Detection2D, "BoundingBox2D": BoundingBox2D}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    boxes, lines = [], []
    node = SimpleNamespace(
        last_detection_stamp_ns=0,
        detection_publisher=SimpleNamespace(publish=boxes.append),
        los_publisher=SimpleNamespace(publish=lines.append),
        los_estimator=TargetLosEstimator(600.0, (768, 480)),
        get_logger=lambda: SimpleNamespace(error=lambda text: pytest.fail(text)))
    publish = namespace["publish_detections"]
    stamp = Time(sec=123, nanosec=456)
    publish(node, (758.5, 470.5, 20.0, 20.0), stamp, np.eye(3))
    assert boxes[-1].header.stamp == lines[-1].header.stamp == stamp
    assert boxes[-1].bbox.center.position.x == 768.5
    assert lines[-1].header.frame_id == "camera_flu"
    assert lines[-1].twist.linear.z == pytest.approx(math.atan2(-.5 / 600, 1))
    assert lines[-1].twist.linear.x == lines[-1].twist.angular.x == 0
    publish(node, None, Time(sec=124))
    assert len(boxes) == len(lines) == 2
    assert boxes[-1].header.frame_id == lines[-1].header.frame_id == ""
    assert node.los_estimator.previous is None
