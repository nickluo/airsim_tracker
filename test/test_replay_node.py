"""The recorded-video replay (replay_tracker_node.py) and the seams of AirSimTrackerNode it uses.

The replay node subclasses the production tracker node and relies on a handful of its methods
keeping their contract. Both modules are read with ast and the methods under test are compiled
into stand-in classes, so neither TensorRT, a GPU, AirSim nor a ROS node is needed here. When one
of these tests fails after a change to airsim_tracker_node.py, the replay needs the same change.
"""
import ast
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from airsim_tracker.replay_support import PoseTimeline, ReplayError, YoloEventSpy

PACKAGE = Path(__file__).parents[1] / 'airsim_tracker'
BASE = PACKAGE / 'airsim_tracker_node.py'
REPLAY = PACKAGE / 'replay_tracker_node.py'


def class_from(path, name):
    tree = ast.parse(path.read_text())
    return next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == name)


def method_of(node_class, name):
    return next(item for item in node_class.body if isinstance(item, ast.FunctionDef) and item.name == name)


def argument_names(function):
    """(positional argument names, names of arguments that have a default)."""
    positional = [argument.arg for argument in function.args.args]
    defaults = positional[len(positional) - len(function.args.defaults):] if function.args.defaults else []
    return tuple(positional), tuple(defaults)


def lift(path, class_name, *methods, base=object, **namespace):
    """Compile method(s) of `class_name` (never imported) into a subclass of `base`."""
    body = [method_of(class_from(path, class_name), name) for name in methods]
    probe = ast.ClassDef(name='Probe', bases=[ast.Name(id='Base', ctx=ast.Load())], keywords=[],
                         body=body, decorator_list=[])
    scope = dict(namespace, Base=base)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[probe], type_ignores=[])), str(path), 'exec'),
         scope)
    return scope['Probe']


class Never:
    """A stand-in that fails the test as soon as it is used."""

    def __init__(self, why):
        self.why = why

    def __call__(self, *args, **kwargs):
        raise AssertionError(self.why)


# ---- the seams of the production node -----------------------------------------------------------------
@pytest.mark.parametrize('method, positional, optional', [
    ('read_image_from_airsim', ('self', 'airsim_client', 'image_request'), ()),
    ('process_frame_callback', ('self', 'airsim_client', 'image_request'), ()),
    ('publish_detections', ('self', 'box', 'timestamp', 'camera_rotation', 'reanchored'),
     ('timestamp', 'camera_rotation', 'reanchored')),
    ('tracker_trigger_callback', ('self', 'msg'), ()),
    ('process', ('self',), ()),
    ('start_preview', ('self',), ()),
    ('preview_loop', ('self',), ()),
])
def test_the_seams_keep_their_signatures(method, positional, optional):
    assert argument_names(method_of(class_from(BASE, 'AirSimTrackerNode'), method)) == (positional, optional)


def test_the_frame_loop_pulls_its_image_through_read_image_from_airsim():
    frame_loop = method_of(class_from(BASE, 'AirSimTrackerNode'), 'process_frame_callback')
    calls = [node for node in ast.walk(frame_loop) if isinstance(node, ast.Call)
             and getattr(node.func, 'attr', '') == 'read_image_from_airsim']
    assert len(calls) == 1
    call = calls[0]
    assert [argument.id for argument in call.args] == ['airsim_client', 'image_request']
    assert not call.keywords
    unpacked = [target for node in ast.walk(frame_loop) if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Tuple)]
    assert ['frame', 'frame_ts'] in [[item.id for item in target.elts] for target in unpacked]


def test_read_image_from_airsim_sets_the_capture_time_rotation_and_returns_image_and_time():
    method = method_of(class_from(BASE, 'AirSimTrackerNode'), 'read_image_from_airsim')
    assignments = [node for node in ast.walk(method) if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Attribute) and target.attr == 'frame_camera_rotation'
        for target in node.targets)]
    assert len(assignments) == 1, 'the capture-time rotation is handed over through self.frame_camera_rotation'
    assert any(isinstance(call, ast.Call) and getattr(call.func, 'attr', '') == 'quat2rot_from_ned2enu'
               for call in ast.walk(assignments[0].value)), 'and it is a camera-FLU -> world-ENU rotation'
    returns = [node for node in ast.walk(method) if isinstance(node, ast.Return)]
    assert returns and all(isinstance(node.value, ast.Tuple) and len(node.value.elts) == 2
                           for node in returns)
    image_returns = [node for node in returns
                     if [getattr(item, 'id', '') for item in node.value.elts] == ['img_bgr', 'ts']]
    assert len(image_returns) == 1
    for node in returns:
        if node not in image_returns:                        # no image: (None, 0.0)
            assert isinstance(node.value.elts[0], ast.Constant) and node.value.elts[0].value is None


def test_the_published_box_goes_with_the_capture_time_rotation_as_third_argument():
    calls = [node for node in ast.walk(method_of(class_from(BASE, 'AirSimTrackerNode'), 'process_frame_callback'))
             if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'publish_detections']
    assert [[argument.id for argument in call.args] for call in calls] == [
        ['realtime_box', 'prediction_stamp', 'current_R_cam']]
    assert [keyword.arg for call in calls for keyword in call.keywords] == ['reanchored']


def test_construction_ends_by_starting_the_preview():
    constructor = method_of(class_from(BASE, 'AirSimTrackerNode'), '__init__')
    last = constructor.body[-1]
    assert isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
    assert last.value.func.attr == 'start_preview' and not last.value.args


def test_the_preview_loop_checks_its_stop_flag_first_and_keeps_the_timing_bookkeeping_afterwards():
    loop = method_of(class_from(BASE, 'AirSimTrackerNode'), 'preview_loop')
    while_at = next(index for index, statement in enumerate(loop.body) if isinstance(statement, ast.While))
    condition = loop.body[while_at].test
    first = condition.values[0] if isinstance(condition, ast.BoolOp) else condition
    assert (isinstance(first, ast.UnaryOp) and isinstance(first.op, ast.Not)
            and first.operand.func.attr == 'is_set'
            and first.operand.func.value.attr == 'preview_stop')
    stored = {node.attr for statement in loop.body[while_at + 1:] for node in ast.walk(statement)
              if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)}
    assert {'_prof', '_prof_n', '_prof_prev_wall', '_last_rpc_seconds', '_gc_collect_frame'} <= stored


def test_shared_data_is_a_module_level_dict_the_frame_code_looks_up_by_name():
    """The replay replaces that dict by one that logs the detector jobs; that only works while
    every user looks the name up as a module global at call time."""
    tree = ast.parse(BASE.read_text())
    assignments = [node for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == 'shared_data' for target in node.targets)]
    assert len(assignments) == 1 and isinstance(assignments[0].value, ast.Dict)
    frame_loop = method_of(class_from(BASE, 'AirSimTrackerNode'), 'process')
    loads = [node for node in ast.walk(frame_loop) if isinstance(node, ast.Name) and node.id == 'shared_data']
    assert loads and all(isinstance(node.ctx, ast.Load) for node in loads)


def test_construction_waits_for_the_preview_loop_before_the_replay_starts():
    """The timing bookkeeping the frame loop reads is made at the end of the base preview loop,
    which runs in another thread: __init__ joins that thread before anything can issue ON."""
    constructor = method_of(class_from(REPLAY, 'ReplayTrackerNode'), '__init__')
    calls = [ast.unparse(node.func) for node in ast.walk(constructor) if isinstance(node, ast.Call)]
    join = next(index for index, call in enumerate(calls) if call.endswith('preview_thread.join'))
    assert any(call.endswith('_init_replay') for call in calls[join + 1:])
    assert not any(call.endswith('_init_replay') for call in calls[:join + 1])


def test_on_drops_the_old_tracker_before_starting_the_frame_loop():
    callback = method_of(class_from(BASE, 'AirSimTrackerNode'), 'tracker_trigger_callback')
    texts = [ast.unparse(statement) for statement in ast.walk(callback) if isinstance(statement, ast.Assign)]
    reset = next(index for index, text in enumerate(texts) if text == 'self.tracker = None')
    start = next(index for index, text in enumerate(texts) if text.startswith('self.work_thread = '))
    assert reset < start and 'self.process' in texts[start]


# ---- ON / OFF with synthetic headers, called from another thread ----------------------------------------
class StatusText:
    WARNING = 1

    def __init__(self, severity=0, text=''):
        self.severity, self.text = severity, text


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class Resettable:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


def shared_state():
    return {'frame_to_process': None, 'new_detections': None, 'roi_info': None,
            'process_new_frame': False, 'detection_ready': False, 'idle': True,
            'lock': threading.Lock(), 'exit_event': threading.Event(), 'trt_thread_dead': False}


def fake_node_state(node):
    """What tracker_trigger_callback() touches on its node; its threads only record."""
    node.running, node.previews, node.work_starts, node.detector_starts = False, 0, 0, 0
    node.preview_stop = threading.Event()
    node.preview_thread = SimpleNamespace(join=lambda **_: None)
    node.status_text_publisher = Publisher()
    node.los_estimator = Resettable()
    node.tracker = object()
    for name, value in (('cam_focal_length', 1.0), ('cam_width_px', 2), ('cam_height_px', 3),
                        ('TRT_ENGINE_PATH', 'engine'), ('YOLO_CONF_THRESHOLD', 0.4),
                        ('YOLO_NMS_THRESHOLD', 0.4), ('TARGET_CLASS_ID', 0),
                        ('MAX_BOX_AREA_RATIO', 0.8)):
        setattr(node, name, value)


def tracker_trigger_node():
    """A node carrying the production tracker_trigger_callback(), with the production module's
    shared_data dict standing in as a fresh dict and the threads only recording."""
    holder = {}
    probe = lift(BASE, 'AirSimTrackerNode', 'tracker_trigger_callback', shared_data=shared_state(),
                 threading=threading, StatusText=StatusText,
                 KalmanFilter=lambda **kwargs: SimpleNamespace(**kwargs),
                 trt_worker=lambda *args: holder['node'].detector_starts + 1)
    node = probe()
    holder['node'] = node

    def work():
        node.work_starts += 1

    def detector(*args):
        node.detector_starts += 1

    node.process, node.detector = work, detector
    node.tracker_trigger_callback.__globals__['trt_worker'] = detector
    fake_node_state(node)
    node.published = []

    def publish_detections(box, timestamp=None, camera_rotation=None, reanchored=False):
        node.published.append(box)

    def start_preview():
        node.previews += 1

    node.publish_detections, node.start_preview = publish_detections, start_preview
    node.shared = node.tracker_trigger_callback.__globals__['shared_data']
    return node


def header(kind):
    return SimpleNamespace(frame_id=kind)


def test_on_starts_detector_and_frame_loop_once_and_never_the_preview():
    node = tracker_trigger_node()
    node.tracker_trigger_callback(header('ON'))
    assert node.running and node.detector_starts == 1 and node.work_starts == 1
    assert node.tracker is None                              # nothing left from an earlier run
    assert node.tracker_initialized is False and node.display_box is None
    assert node.previews == 0 and node.preview_stop.is_set()
    assert not node.shared['exit_event'].is_set()
    node.tracker_trigger_callback(header('ON'))              # already running: nothing happens
    assert node.detector_starts == 1 and node.work_starts == 1


def test_off_stops_everything_publishes_no_target_and_restarts_the_preview():
    node = tracker_trigger_node()
    node.tracker_trigger_callback(header('ON'))
    node.trt_thread.join()
    node.work_thread.join()
    node.tracker_trigger_callback(header('OFF'))
    assert not node.running and node.published == [None] and node.previews == 1
    assert not node.shared['exit_event'].is_set()            # cleared for the next ON
    assert node.status_text_publisher.messages[-1].text == 'Tracker Stopped.'
    node.tracker_trigger_callback(header('OFF'))              # not running: nothing happens
    assert node.published == [None] and node.previews == 1


def test_on_after_off_runs_again():
    node = tracker_trigger_node()
    node.tracker_trigger_callback(header('ON'))
    node.trt_thread.join()
    node.work_thread.join()
    node.tracker_trigger_callback(header('OFF'))
    node.tracker_trigger_callback(header('ON'))
    assert node.running and node.detector_starts == 2 and node.work_starts == 2


@pytest.mark.parametrize('kind', ['MISSION', 'DISMISS', '', 'on'])
def test_other_trigger_names_do_nothing(kind):
    node = tracker_trigger_node()
    node.tracker_trigger_callback(header(kind))
    assert not node.running and node.work_starts == 0 and node.previews == 0


def test_a_tracker_found_on_the_node_is_reinitialised_not_rebuilt():
    initialize = lift(BASE, 'AirSimTrackerNode', 'initialize_tracker_from_box',
                      TrackerWrapper=Never('the preloaded tracker must be reused')).initialize_tracker_from_box

    class Existing:
        tracker_type = 'nanotrack'

        def __init__(self):
            self.initialised_with = None

        def initialize(self, frame, box):
            self.initialised_with = (frame, box)
            return True

    existing = Existing()
    node = SimpleNamespace(TRACKER_TYPE='nanotrack', tracker=existing, tracker_initialized=False)
    assert initialize(node, 'frame', (1, 2, 3, 4)) is True
    assert node.tracker is existing and node.tracker_initialized
    assert existing.initialised_with == ('frame', (1, 2, 3, 4))
    assert (node.display_box, node.previous_box) == ((1, 2, 3, 4), (1, 2, 3, 4))


def test_a_failed_initialisation_is_reported_not_raised():
    initialize = lift(BASE, 'AirSimTrackerNode', 'initialize_tracker_from_box',
                      TrackerWrapper=Never('the preloaded tracker must be reused')).initialize_tracker_from_box

    class Broken:
        tracker_type = 'nanotrack'

        def initialize(self, frame, box):
            return False

    node = SimpleNamespace(TRACKER_TYPE='nanotrack', tracker=Broken(), tracker_initialized=True)
    assert initialize(node, 'frame', (1, 2, 3, 4)) is False and node.tracker_initialized is False


# ---- the replay node's own pieces -----------------------------------------------------------------------
def yaw(degrees):
    return Rotation.from_euler('z', degrees, degrees=True).as_quat()


class RecordingLogger:
    def __init__(self):
        self.errors, self.infos = [], []

    def error(self, *args, **kwargs):
        self.errors.append(args[0])

    def info(self, *args, **kwargs):
        self.infos.append(args[0])

    def warn(self, *args, **kwargs):
        self.errors.append(args[0])


class RecordingBase:
    def __init__(self):
        self.calls, self.logger = [], RecordingLogger()

    def get_logger(self):
        return self.logger

    def publish_detections(self, box, timestamp=None, camera_rotation=None, reanchored=False):
        self.calls.append((box, timestamp, camera_rotation, reanchored))
        # what the base class does when it is given a box but no camera rotation
        if box is not None and camera_rotation is None:
            self.get_logger().error('Cannot publish valid LOS without a camera rotation')
        return 'published'


def replay_reader():
    import cv2
    return lift(REPLAY, 'ReplayTrackerNode', 'read_image_from_airsim', cv2=cv2, np=np, time=time)


def reader_node(timeline, pending, frame_id_counter=41, pairing='slerp'):
    node = replay_reader()()
    node._replay_pending = pending
    node._replay_poses = timeline
    node._replay_pose_pairing = pairing
    node._replay_frame_times_us = [100000000 + index * 16667 for index in range(10)]
    node._replay_frame_index_by_id = {}
    node.frame_id_counter = frame_id_counter
    return node


def test_a_frame_comes_out_as_three_channel_grey_with_its_capture_time_rotation():
    timeline = PoseTimeline([(100.0, yaw(0)), (101.0, yaw(90))], max_gap=2.0)
    node = reader_node(timeline, (np.arange(12, dtype=np.uint8).reshape(3, 4), 100.5, 7))
    image, stamp = node.read_image_from_airsim(None, None)
    assert stamp == 100.5 and image.shape == (3, 4, 3)
    assert all(np.array_equal(image[:, :, channel], image[:, :, 0]) for channel in range(3))
    assert np.allclose(node.frame_camera_rotation, timeline.pose_at(100.5)[0])
    assert node._replay_frame_pose_valid and node._replay_frame_index == 7
    assert node._replay_frame_index_by_id == {42: 7}       # the id the frame loop is about to assign
    assert node._replay_pending is None and node._last_rpc_seconds >= 0
    assert node._replay_frame_stamp_ns == (100000000 + 7 * 16667) * 1000   # the frame's microseconds


def test_with_the_on_board_pairing_the_nearest_sample_is_taken_not_an_interpolation():
    timeline = PoseTimeline([(100.0, yaw(0)), (101.0, yaw(90))], max_gap=2.0)
    node = reader_node(timeline, (np.zeros((3, 4), np.uint8), 100.75, 7), pairing='nearest')
    node.read_image_from_airsim(None, None)
    assert np.allclose(node.frame_camera_rotation, timeline.pose_at(100.75, 'nearest')[0])
    assert not np.allclose(node.frame_camera_rotation, timeline.pose_at(100.75, 'slerp')[0])


def far_from_every_sample():
    return PoseTimeline([(90.0, yaw(45))], max_gap=0.2)


def test_far_from_every_gimbal_sample_the_last_rotation_is_kept_but_flagged_unknown():
    """The identity would look like a jump of the target to the tracker; the nearest rotation is
    what the on-board tracker uses. It is too old for a line of sight, though."""
    node = reader_node(far_from_every_sample(), (np.zeros((3, 4), np.uint8), 100.5, 0))
    _, stamp = node.read_image_from_airsim(None, None)
    assert stamp == 100.5
    assert np.allclose(node.frame_camera_rotation, Rotation.from_euler('z', 45, degrees=True).as_matrix())
    assert not node._replay_frame_pose_valid


def test_without_any_gimbal_sample_the_rotation_is_the_identity_and_flagged_unknown():
    node = reader_node(PoseTimeline(), (np.zeros((3, 4), np.uint8), 100.5, 0))
    _, stamp = node.read_image_from_airsim(None, None)
    assert stamp == 100.5
    assert np.array_equal(node.frame_camera_rotation, np.eye(3)) and not node._replay_frame_pose_valid


def test_without_a_frame_the_reader_reports_no_frame():
    node = reader_node(PoseTimeline(), None)
    assert node.read_image_from_airsim(None, None) == (None, 0.0)


class NanoTime:
    """Stand-in for rclpy.time.Time that keeps the nanoseconds."""

    def __init__(self, nanoseconds=None, seconds=None):
        self.nanoseconds = nanoseconds if nanoseconds is not None else int(seconds * 1e9)

    def to_msg(self):
        return self.nanoseconds


def quiet_logger_class(logger):
    """The node module's QuietAboutThat, lifted the same way as the methods that use it."""
    scope = {'logger': logger}
    tree = ast.parse(REPLAY.read_text())
    quiet = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == 'QuietAboutThat')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[quiet], type_ignores=[])), str(REPLAY), 'exec'), scope)
    return scope['QuietAboutThat']


def publisher_node(pose_valid, predicting=False, clock=None):
    node = lift(REPLAY, 'ReplayTrackerNode', 'publish_detections', '_publish_without_pose',
                'get_logger', QuietAboutThat=quiet_logger_class,
                base=RecordingBase, Time=NanoTime, np=np)()
    node._replay_quiet_los, node._replay_quiet_logger = False, None
    node._replay_frame_pose_valid = pose_valid
    node.PUBLISH_PREDICTION = predicting
    node._replay_frame_stamp_ns = 1798001365035644000
    node.last_detection_stamp_ns = 1798001365035644000
    node._replay_clock = clock
    return node


def test_no_line_of_sight_rotation_is_passed_on_when_the_pose_is_unknown():
    node = publisher_node(pose_valid=False)
    rotation = Rotation.from_euler('z', 0.3).as_matrix()
    assert node.publish_detections((1.0, 2.0, 3.0, 4.0), 100.0, rotation, True) == 'published'
    assert node.calls == [((1.0, 2.0, 3.0, 4.0), node._replay_frame_stamp_ns, None, True)]
    assert node._replay_published and node._replay_last_published == (1.0, 2.0, 3.0, 4.0)
    assert node._replay_last_reanchored
    # the base class would report the missing rotation on every such frame: not here
    assert node.logger.errors == []                              # the missing pose was not reported
    assert node.get_logger() is node.logger                     # the node's own logger is back


def test_the_quiet_flag_is_cleared_even_when_the_base_class_raises():
    class RaisingBase(RecordingBase):
        def publish_detections(self, box, timestamp=None, camera_rotation=None, reanchored=False):
            raise RuntimeError('publisher gone')

    node = lift(REPLAY, 'ReplayTrackerNode', 'publish_detections', '_publish_without_pose',
                'get_logger', QuietAboutThat=quiet_logger_class,
                base=RaisingBase, Time=NanoTime, np=np)()
    node._replay_quiet_los, node._replay_quiet_logger = False, None
    node._replay_frame_pose_valid, node.PUBLISH_PREDICTION = False, True
    node._replay_clock = None
    with pytest.raises(RuntimeError):
        node.publish_detections((0, 0, 1, 1), 100.0, np.eye(3))
    assert node._replay_quiet_los is False and node.get_logger() is node.logger


def test_the_no_target_of_a_frame_needs_no_pose_and_logs_nothing():
    node = publisher_node(pose_valid=False)
    node.publish_detections(None, 100.0, np.eye(3))
    assert node.calls == [(None, node._replay_frame_stamp_ns, None, False)] and node.logger.errors == []


def test_with_a_known_pose_the_rotation_and_the_exact_frame_stamp_go_through():
    node = publisher_node(pose_valid=True)
    rotation = Rotation.from_euler('z', 0.3).as_matrix()
    node.publish_detections((1.0, 2.0, 3.0, 4.0), 1798001365.0356442, rotation)
    # the float seconds the base class works with are not exact to the microsecond at this
    # size; the frame's own integer stamp is
    assert node.calls == [((1.0, 2.0, 3.0, 4.0), 1798001365035644000, rotation, False)]
    assert node._replay_last_published == (1.0, 2.0, 3.0, 4.0) and not node._replay_last_reanchored


def test_with_publish_prediction_the_stamp_is_left_to_the_base_class():
    node = publisher_node(pose_valid=True, predicting=True)
    rotation = Rotation.from_euler('z', 0.3).as_matrix()
    node.publish_detections(None, 12345, rotation)
    assert node.calls == [(None, 12345, rotation, False)] and node._replay_last_published is None


class Clock:
    def __init__(self, now):
        self._now = now

    def now(self):
        return self._now


def test_the_no_target_of_trigger_off_is_stamped_on_the_recorded_time_axis():
    """The base class stamps it with the PC clock; in a replay that is days after the frames."""
    node = publisher_node(pose_valid=False, clock=Clock(1798001371.640))
    node.publish_detections(None)
    assert node.calls == [(None, 1798001371640000000, None, False)]
    node._replay_clock = Clock(1798001360.0)                  # a clock that lags the last box
    node.publish_detections(None)
    assert node.calls[-1] == (None, node.last_detection_stamp_ns + 1000, None, False)


def test_without_a_replay_clock_a_missing_stamp_stays_missing():
    node = publisher_node(pose_valid=True, clock=None)
    node.publish_detections(None)
    assert node.calls == [(None, None, None, False)]


def test_the_kalman_filter_takes_its_intrinsics_from_the_node_attributes():
    """They are read at trigger ON; the replay sets them from the recording."""
    callback = method_of(class_from(BASE, 'AirSimTrackerNode'), 'tracker_trigger_callback')
    built = [node for node in ast.walk(callback) if isinstance(node, ast.Call)
             and getattr(node.func, 'id', '') == 'KalmanFilter']
    assert len(built) == 1
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in built[0].keywords}
    assert keywords == {'focal_length': 'self.cam_focal_length',
                        'img_center': '(self.cam_width_px / 2, self.cam_height_px / 2)'}


def test_the_trigger_subscription_the_replay_takes_away_exists():
    constructor = method_of(class_from(BASE, 'AirSimTrackerNode'), '__init__')
    assigned = {target.attr for node in ast.walk(constructor) if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Attribute)}
    assert 'tracker_trigger_sub' in assigned


class Wrapper:
    """The TrackerWrapper contract: initialize(frame, box) -> bool, update(frame) -> (ok, box)."""

    def __init__(self, **kwargs):
        self.tracker = WorkingTracker()

    def initialize(self, frame, box):
        return self.tracker.initialize(frame, box)

    def update(self, frame):
        return self.tracker.update(frame)


def warm_up(wrapper):
    node = lift(REPLAY, 'ReplayTrackerNode', '_warm_up_tracker', TrackerWrapper=wrapper,
                np=np, cv2=cv2, ReplayError=ReplayError, time=time)()
    node.NANOTRACK_BACKBONE, node.NANOTRACK_HEAD = 'backbone', 'head'
    node.ENABLE_DCF, node.DCF_FIXED_TEMPLATE, node.DCF_LEARNING_RATE = True, True, 0.01
    node.DCF_LAMBDA, node.DCF_PSR_THRESH = 1e-4, 5.0
    node.logger = RecordingLogger()
    node.get_logger = lambda: node.logger
    return node


class WorkingTracker:
    tracker_type = 'nanotrack'

    def __init__(self, **kwargs):
        self.calls = []

    def initialize(self, frame, box):
        self.calls.append(('initialize', frame.shape))
        return True

    def update(self, frame):
        self.calls.append(('update', frame.shape))
        return True, (1, 2, 3, 4)


class EngineThatRunsButDoesNotTrack(WorkingTracker):
    def update(self, frame):
        return False, None          # what TrackerWrapper.update() answers after an exception


class EngineThatDoesNotInitialise(WorkingTracker):
    def initialize(self, frame, box):
        return False


@pytest.mark.parametrize('tracker_class', [EngineThatRunsButDoesNotTrack, EngineThatDoesNotInitialise])
def test_a_warm_up_on_which_the_tracker_does_not_run_ends_the_replay(tracker_class):
    class Failing(Wrapper):
        def __init__(self, **kwargs):
            self.tracker = tracker_class()

    node = warm_up(Failing)
    with pytest.raises(ReplayError, match='did not run on a warm-up frame'):
        node._warm_up_tracker()
    assert not hasattr(node, 'tracker')          # nothing left for the base class to reuse


def test_a_warm_up_on_which_the_tracker_runs_installs_it_and_draws_once():
    created = []

    class Noting(Wrapper):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            created.append(self.tracker)

    rectangles = []
    real_rectangle = cv2.rectangle

    def counting_rectangle(image, *args, **kwargs):
        rectangles.append((image.shape, args))
        return real_rectangle(image, *args, **kwargs)

    node = warm_up(Noting)
    cv2.rectangle = counting_rectangle
    try:
        node._warm_up_tracker()
    finally:
        cv2.rectangle = real_rectangle
    assert node.tracker.tracker is created[0]   # installed for the base class to reuse
    assert created[0].calls == [('initialize', (240, 320, 3)), ('update', (240, 320, 3))]
    assert len(rectangles) == 1 and isinstance(rectangles[0][1][1], tuple)   # the (x, y, w, h) form
    assert 0 <= node._replay_warmup_ms < 5000 and not node.logger.errors


def test_the_preview_is_started_with_its_stop_flag_set_and_never_runs_its_loop():
    class Base:
        def __init__(self):
            self.loop_runs = 0

        def preview_loop(self):
            self.loop_runs += 1

    node = lift(REPLAY, 'ReplayTrackerNode', 'start_preview', base=Base, threading=threading)()
    node.start_preview()
    node.preview_thread.join(timeout=2.0)
    assert node.preview_stop.is_set() and not node.preview_thread.is_alive() and node.loop_runs == 1


class Source:
    def __init__(self, frame_count, delivery_count, returned, skipped):
        self.frame_count, self.delivery_count = frame_count, delivery_count
        self.returned, self.skipped = returned, skipped


@pytest.mark.parametrize('source, expected', [
    (Source(697, 697, 696, 1), (696, 1, 0)),       # one slow frame
    (Source(697, 349, 349, 0), (349, 0, 0)),       # stride 2, all delivered: nothing "not reached"
    (Source(697, 349, 300, 4), (300, 4, 45)),      # OFF cut the window short
    (None, (0, 0, 0)),
])
def test_the_summary_counts_only_frames_that_were_due_as_undelivered(source, expected):
    node = lift(REPLAY, 'ReplayTrackerNode', '_trace_footer', '_trace_yolo_events',
                base=RecordingBase, _stats=lambda values: {'mean': 0, 'p95': 0, 'max': 0},
                YoloEventSpy=YoloEventSpy, base_module=SimpleNamespace(shared_data={}))()
    node._replay_source, node._replay_trace = source, None
    node._replay_proc_ms = [1.0] * (source.returned if source else 0)
    node._replay_yolo_jobs, node._replay_yolo_hits = 0, 0
    node._replay_detector_deaths, node._replay_warmup_ms = 0, None
    summary = node._trace_footer(None)
    assert (summary['processed'], summary['skipped'], summary['undelivered']) == expected
    assert summary['skipped'] == (source.skipped if source else 0)


def replay_module():
    try:
        from airsim_tracker import replay_tracker_node
    except ImportError:  # pragma: no cover - TensorRT / pycuda / AirSim client not installed
        pytest.skip('needs the tracker node dependencies (tensorrt, pycuda, cosysairsim)')
    return replay_tracker_node


def test_stats_gives_the_ninety_fifth_percentile_not_the_median():
    stats = replay_module()._stats(list(range(1, 101)))
    assert (stats['mean'], stats['p95'], stats['max']) == (50.5, 96.0, 100)   # index int(0.95 * n)
    assert replay_module()._stats([]) == {'mean': 0.0, 'p95': 0.0, 'max': 0.0}



# ---- the replay node's own bookkeeping and scheduler, lifted like the methods above ----------------------
import os
import traceback

from airsim_tracker.replay_support import (  # noqa: E402
    board_tracker_settings, differing_settings)


def function(path, name, **namespace):
    """Compile a module-level function of the replay module (never imported)."""
    node = next(item for item in ast.parse(path.read_text()).body
                if isinstance(item, ast.FunctionDef) and item.name == name)
    scope = dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), scope)
    return scope[name]


class FullLogger:
    def __init__(self):
        self.errors, self.warnings, self.infos = [], [], []

    def error(self, *args, **kwargs):
        self.errors.append(args[0])

    def warn(self, *args, **kwargs):
        self.warnings.append(args[0])

    def info(self, *args, **kwargs):
        self.infos.append(args[0])


class Trace:
    """TraceWriter stand-in keeping every record, like the real one counts them."""

    def __init__(self):
        self.lines, self.records, self.closed = [], 0, False

    def write(self, record):
        self.lines.append(record)
        self.records += 1

    def close(self):
        self.closed = True


def footer_node(**attributes):
    node = lift(REPLAY, 'ReplayTrackerNode', '_trace_footer', '_trace_yolo_events', base=RecordingBase,
                _stats=lambda values: replay_module()._stats(values), YoloEventSpy=YoloEventSpy,
                base_module=SimpleNamespace(shared_data={}))()
    node._replay_source, node._replay_trace, node._replay_proc_ms = None, Trace(), [1.0, 2.0, 3.0, 10.0]
    node._replay_detector_deaths, node._replay_warmup_ms = 1, 12.5
    node._replay_yolo_jobs, node._replay_yolo_hits = 4, 2
    for name, value in attributes.items():
        setattr(node, name, value)
    return node


def test_the_footer_counts_processed_skipped_and_undelivered_frames_and_is_the_last_record():
    node = footer_node(_replay_source=Source(10, 10, 7, 3))
    summary = node._trace_footer(None)
    assert (summary['frames'], summary['deliverable'], summary['processed']) == (10, 10, 4)
    assert (summary['skipped'], summary['undelivered']) == (3, 0)      # 10 frames: 7 returned, 3 skipped
    assert (summary['detector_deaths'], summary['yolo_jobs'], summary['yolo_detections']) == (1, 4, 2)
    assert summary['warmup_ms'] == 12.5 and summary['error'] is None
    assert summary['records'] == 1 and node._replay_trace.lines[-1] is summary
    node._replay_source = Source(10, 10, 5, 3)                         # OFF cut the rest off
    summary = node._trace_footer('boom')
    assert (summary['skipped'], summary['undelivered'], summary['error']) == (3, 2, 'boom')
    assert summary['records'] == 2 and node._replay_trace.lines[-1] is summary
    node._replay_source = Source(10, 5, 5, 0)                         # stride 2, all delivered
    assert node._trace_footer(None)['undelivered'] == 0               # the stride is not OFF cutting frames off
    assert node._replay_trace.records == 3                            # every call is one more record
    node._replay_source = None                                        # the frame loop never got that far
    bare = node._trace_footer(None)
    assert (bare['frames'], bare['undelivered'], bare['records']) == (0, 0, 4)


def frame_node(**attributes):
    node = lift(REPLAY, 'ReplayTrackerNode', '_trace_frame', base=RecordingBase, np=np, time=time)()
    node._replay_trace, node._replay_proc_ms = Trace(), []
    node._replay_frame_stamp_ns, node._replay_frame_index = 1798001365035644000, 7
    node.last_status_text_index, node.tracker_initialized, node.display_box = 2, True, (20, 10, 8, 8)
    node._replay_published, node._replay_last_published, node._replay_last_reanchored = True, (21.0, 10.5, 8.0, 8.0), True
    node._replay_frame_pose_valid, node.yolo_lost, node.jump_counter = False, 0, 1
    node._replay_frame_wait, node._replay_frame_read = 0.012, 0.0003
    for name, value in attributes.items():
        setattr(node, name, value)
    return node


def test_a_processed_frame_is_traced_with_its_time_boxes_flags_and_timings():
    node = frame_node()
    node._trace_frame(True, time.perf_counter() - 0.002)
    (record,) = node._replay_trace.lines
    assert (record['type'], record['frame']) == ('frame', 7)
    assert record['t'] == pytest.approx(1798001365.035644, abs=1e-6)       # the frame's integer stamp
    assert (record['state'], record['tracking'], record['tracker_box']) == (2, True, [20, 10, 8, 8])
    assert (record['bbox'], record['published'], record['reanchored'], record['pose']) == (
        [21.0, 10.5, 8.0, 8.0], True, True, False)                          # what went out, with its flags
    assert (record['yolo_lost'], record['jump_counter']) == (0, 1)
    assert record['wait_ms'] == pytest.approx(12.0) and record['read_ms'] == pytest.approx(0.3)
    assert 1.0 <= record['proc_ms'] <= 50.0 and node._replay_proc_ms == [record['proc_ms']]


def test_a_frame_without_a_publish_carries_no_box_and_an_unprocessed_frame_is_not_traced():
    node = frame_node(_replay_published=False)
    node._trace_frame(True, time.perf_counter())
    record = node._replay_trace.lines[-1]
    assert record['bbox'] is None and record['published'] is False
    node._trace_frame(False, time.perf_counter())
    assert len(node._replay_trace.lines) == 1 and len(node._replay_proc_ms) == 1


def test_reading_a_frame_starts_the_publish_bookkeeping_of_that_frame_over():
    node = reader_node(PoseTimeline(), None)
    node._replay_published, node._replay_frame_pose_valid = True, True      # left over from the frame before
    node.read_image_from_airsim(None, None)
    assert node._replay_published is False and node._replay_frame_pose_valid is False


def test_every_detector_job_becomes_a_trace_record_named_by_its_frame():
    spy = YoloEventSpy({'lock': threading.Lock()})
    node = lift(REPLAY, 'ReplayTrackerNode', '_trace_yolo_events', YoloEventSpy=YoloEventSpy,
                base_module=SimpleNamespace(shared_data=spy))()
    node._replay_trace, node._replay_frame_index_by_id, node._replay_frame_index = Trace(), {41: 6, 42: 7}, 7
    node._replay_yolo_jobs = node._replay_yolo_hits = 0
    spy['frame_id'], spy['roi_info'], spy['process_new_frame'] = 41, None, True
    spy['new_detections'], spy['processed_frame_id'], spy['detection_ready'] = [[1, 2, 3, 4]], 41, True
    spy['detection_ready'], spy['frame_id'], spy['roi_info'], spy['process_new_frame'] = False, 42, (0, 0, 10, 10), True
    spy['new_detections'], spy['processed_frame_id'], spy['detection_ready'] = None, 42, True
    node._trace_yolo_events()
    assert (node._replay_yolo_jobs, node._replay_yolo_hits) == (2, 1)
    assert [(r['type'], r['frame'], r['detections'], r['roi'], r['served_frame']) for r in node._replay_trace.lines] == [
        ('yolo', 6, [[1, 2, 3, 4]], None, 7), ('yolo', 7, None, (0, 0, 10, 10), 7)]
    assert all(r['completed'] and r['latency_ms'] >= 0.0 for r in node._replay_trace.lines)


def test_the_wait_for_a_frame_is_timed_apart_from_reading_and_processing_it():
    class SlowSource:
        def next_frame(self):
            time.sleep(0.02)
            return 'frame'

    node = lift(REPLAY, 'ReplayTrackerNode', '_next_frame', time=time)()
    node._replay_source = SlowSource()
    node._next_frame()
    assert node._replay_pending == 'frame' and 15.0 <= node._replay_frame_wait * 1e3 <= 100.0


# ---- intrinsics and the on-board tracker's settings ------------------------------------------------------
class Estimator:
    def __init__(self, focal_length, centre, rate_tau=0.12):
        self.args, self.rate_tau = (focal_length, centre, rate_tau), rate_tau


class IntrinsicsBase(RecordingBase):
    def __init__(self, fov_deg):
        super().__init__()
        self.logger = FullLogger()
        self.get_logger = lambda: self.logger
        self.fov = np.radians(fov_deg)
        self.cam_width_px, self.cam_height_px = 1536, 960
        self.cam_focal_length = self.cam_width_px * 0.5 / np.tan(self.fov * 0.5)
        self.los_estimator = Estimator(self.cam_focal_length, (768, 480))


class Recording1920x1200:
    width, height = 1920, 1200


def intrinsics_node(fov_deg):
    return lift(REPLAY, 'ReplayTrackerNode', '_set_intrinsics', base=IntrinsicsBase, np=np,
                TargetLosEstimator=Estimator)(fov_deg)


def test_the_recorded_focal_length_wins_over_the_field_of_view_and_sizes_everything_to_the_recording():
    node = intrinsics_node(60.0)                                   # 1662.76 px for 1920: 20 % off the recording
    node._set_intrinsics(Recording1920x1200(), {'camera.fx': '1333.3333333333333', 'camera.cx': '960',
                                                 'camera.cy': '600'}, 'session')
    assert (node.cam_width_px, node.cam_height_px) == (1920, 1200)
    assert node.cam_focal_length == pytest.approx(1333.3333333333333)
    assert node._replay_intrinsics_source == 'session.json'
    # the estimator is rebuilt for the line of sight with the new focal length and the image centre
    assert node.los_estimator.args == (pytest.approx(1333.3333333333333), (960.0, 600.0), 0.12)
    assert any('fx=1333.33 px' in text for text in node.logger.warnings)
    node = intrinsics_node(60.0)
    node._set_intrinsics(Recording1920x1200(), {'camera.fx': '1333.3333333333333', 'camera.cx': '900',
                                                 'camera.cy': '600'}, 'session')
    assert node.los_estimator.args[1] == (960.0, 600.0)            # the tracker assumes the image centre
    assert any('principal point at camera.cx=900' in text for text in node.logger.warnings)


def test_intrinsics_come_from_the_field_of_view_whenever_the_recording_does_not_say():
    for session, source in (({}, 'session'), ({'camera.fx': '0'}, 'session'), ({'camera.fx': 'auto'}, 'session'),
                            ({'camera.fx': '1333.3333333333333'}, 'fov')):
        node = intrinsics_node(60.0)
        node._set_intrinsics(Recording1920x1200(), session, source)
        expected = 1920 * 0.5 / np.tan(np.radians(30.0))
        assert node.cam_focal_length == pytest.approx(expected), (session, source)
        assert node._replay_intrinsics_source == 'camera.fov_deg'
        assert node.los_estimator.args[:2] == (pytest.approx(expected), (960.0, 600.0))
    # close enough to the recording: the field of view is kept and nothing is warned about
    node = intrinsics_node(71.51)
    node._set_intrinsics(Recording1920x1200(), {'camera.fx': '1333.3333333333333'}, 'session')
    assert node._replay_intrinsics_source == 'camera.fov_deg'
    assert not any('session.json' in text for text in node.logger.warnings)      # within 1 %: not worth a warning
    assert node.cam_focal_length == pytest.approx(960 / np.tan(np.radians(71.51) / 2))


class ParameterBase(RecordingBase):
    def __init__(self, values):
        super().__init__()
        self.logger = FullLogger()
        self.get_logger = lambda: self.logger
        self._values, self._replay_declared = values, set(values)

    def get_parameter(self, name):
        return SimpleNamespace(value=self._values[name])


def like_for_like_node(values):
    return lift(REPLAY, 'ReplayTrackerNode', '_warn_if_not_like_the_board', base=ParameterBase, os=os,
                board_tracker_settings=board_tracker_settings, differing_settings=differing_settings)(values)


def test_the_on_board_settings_are_compared_with_the_replay_parameters_and_the_differences_listed():
    session = {'tracker.yolo_conf_threshold': '0.500000', 'tracker.yolo_nms_threshold': '0.450000',
               'tracker.enable_dcf': 'false', 'tracker.yolo_interval': '4',
               'tracker.yolo_engine': '/opt/drone_tracker/models/balloon_finetune.rknn'}
    node = like_for_like_node({'yolo_conf_threshold': 0.4, 'yolo_nms_threshold': 0.4, 'enable_dcf': False,
                               'yolo_interval': 4, 'trt_engine_path': 'engine'})
    node._warn_if_not_like_the_board(session)
    (warning,) = node.logger.warnings
    assert 'yolo_conf_threshold=0.500000 (replay 0.4)' in warning
    assert 'yolo_nms_threshold=0.450000 (replay 0.4)' in warning
    assert 'enable_dcf' not in warning and 'yolo_interval' not in warning       # the same on both
    assert 'detector balloon_finetune.rknn' in warning and 'not a like-for-like reference' in warning
    assert node._replay_board['yolo_engine'].endswith('balloon_finetune.rknn')
    # the same settings: said so, and nothing about a reference that is not one
    node = like_for_like_node({'yolo_conf_threshold': 0.5, 'enable_dcf': False})
    node._warn_if_not_like_the_board({'tracker.yolo_conf_threshold': '0.500000', 'tracker.enable_dcf': 'false'})
    (warning,) = node.logger.warnings
    assert 'ran the compared settings the same way' in warning and 'like-for-like' not in warning
    node._warn_if_not_like_the_board({})                                               # no session: nothing to say
    assert len(node.logger.warnings) == 1


# ---- the scheduler and the shutdown ---------------------------------------------------------------------
class DriveClock:
    """ReplayClock stand-in: real time from the ON time, rate 1 unless said otherwise."""
    latest = None

    def __init__(self, start_time, rate=1.0):
        self.start, self.rate, self.t0 = start_time, rate, time.perf_counter()
        DriveClock.latest = self

    def now(self):
        return self.start + (time.perf_counter() - self.t0) * self.rate

    def seconds_until(self, recorded):
        return max(0.0, recorded - self.now()) / self.rate


class DriveBase:
    """What _drive() touches on its node; the tracker itself only records."""

    def __init__(self):
        self.logger = FullLogger()
        self.issued, self.footer_calls = [], []
        self.running, self.work_thread = False, SimpleNamespace(is_alive=lambda: True)
        self._replay_stop, self._replay_work_failed, self.replay_finished = (threading.Event() for _ in range(3))
        self._replay_exit_on_finish, self._replay_work_error, self._replay_failed = True, None, False
        self._replay_rate = 1.0

    def get_logger(self):
        return self.logger

    def _issue_trigger(self, kind, stamp):
        self.issued.append((kind, stamp))
        self.running = kind == 'ON'                    # what the base callback does to self.running

    def _trace_footer(self, error):
        self.footer_calls.append(error)
        return {'processed': 1, 'deliverable': 2, 'skipped': 0, 'undelivered': 0,
                'proc_ms': {'mean': 1.0, 'p95': 1.0, 'max': 1.0}}


def drive_node(on_time, off_time, **attributes):
    node = lift(REPLAY, 'ReplayTrackerNode', '_drive', base=DriveBase, ReplayClock=DriveClock,
                ReplayError=ReplayError, traceback=traceback, rclpy=SimpleNamespace(ok=lambda: True))()
    node._replay_schedule = SimpleNamespace(on_time=on_time, off_time=off_time)
    for name, value in attributes.items():
        setattr(node, name, value)
    return node


def run_drive(node, after_on=None, timeout=3.0):
    """Run _drive() in a thread; `after_on(node)` runs once ON was issued. True when it ended by itself."""
    thread = threading.Thread(target=node._drive, daemon=True)
    thread.start()
    deadline = time.time() + timeout
    while not node.issued and time.time() < deadline:
        time.sleep(0.001)
    if after_on is not None:
        after_on(node)
    thread.join(timeout=timeout)
    ended = not thread.is_alive()
    if not ended:
        node._replay_stop.set()                      # let a stuck scheduler go before the next test
        thread.join(timeout=2.0)
    return ended


def test_the_schedule_switches_on_at_the_on_time_and_off_when_the_clock_reaches_the_off_time():
    node = drive_node(1000.0, 1000.2)
    assert run_drive(node)
    assert node.issued[0] == ('ON', 1000.0) and node.issued[1][0] == 'OFF'
    assert 1000.2 - 1e-6 <= node.issued[1][1] < 1000.2 + 0.5       # issued when due, and promptly
    assert node._replay_clock is DriveClock.latest and node._replay_clock.start == 1000.0   # the clock runs from ON
    assert node.footer_calls == [None] and node._replay_failed is False and node.replay_finished.is_set()


def test_a_failed_frame_loop_ends_the_replay_at_once_with_its_error():
    node = drive_node(1000.0, 1100.0)                             # a long replay ahead
    assert run_drive(node, after_on=lambda n: (n._replay_work_failed.set(),
                                               setattr(n, '_replay_work_error', 'Traceback: boom')))
    assert [kind for kind, _ in node.issued] == ['ON', 'OFF']
    assert node.issued[1][1] < 1000.0 + 1.0                        # now, not a hundred seconds later
    assert node.footer_calls == ['Traceback: boom'] and node._replay_failed is True
    assert node.replay_finished.is_set() and not node.logger.errors


def test_with_exit_on_finish_false_a_finished_replay_keeps_the_node_up_but_a_failure_still_ends_it():
    node = drive_node(1000.0, 1000.1, _replay_exit_on_finish=False)
    assert run_drive(node)
    assert [kind for kind, _ in node.issued] == ['ON', 'OFF'] and node.footer_calls == [None]
    assert not node.replay_finished.is_set()                       # OFF, footer, and the node stays
    node = drive_node(1000.0, 1100.0, _replay_exit_on_finish=False)
    node._replay_work_error = 'Traceback: boom'
    assert run_drive(node, after_on=lambda n: n._replay_work_failed.set())
    assert node.replay_finished.is_set() and node._replay_failed is True


def test_an_aborted_replay_writes_no_footer_and_never_switches_the_tracker_off():
    node = drive_node(1000.0, 1100.0)
    assert run_drive(node, after_on=lambda n: n._replay_stop.set())
    assert [kind for kind, _ in node.issued] == ['ON']             # destroy_node() stops the frame loop itself
    assert node.footer_calls == [] and node._replay_failed is False and node.replay_finished.is_set()


def test_a_tracker_that_does_not_start_on_trigger_on_fails_the_replay_at_once():
    node = drive_node(1000.0, 1100.0)
    node._issue_trigger = lambda kind, stamp: node.issued.append((kind, stamp))     # ON starts nothing
    assert run_drive(node)
    assert [kind for kind, _ in node.issued] == ['ON']
    assert len(node.footer_calls) == 1 and 'did not start on trigger ON' in node.footer_calls[0]
    assert node._replay_failed is True and node.replay_finished.is_set()
    assert node.logger.errors and 'replay schedule failed' in node.logger.errors[0]


def test_a_summary_that_cannot_be_written_still_ends_the_replay_as_a_failure():
    class FailingBase(DriveBase):
        def _trace_footer(self, error):
            raise OSError(28, 'No space left on device')

    node = lift(REPLAY, 'ReplayTrackerNode', '_drive', base=FailingBase, ReplayClock=DriveClock,
                ReplayError=ReplayError, traceback=traceback, rclpy=SimpleNamespace(ok=lambda: True))()
    node._replay_schedule = SimpleNamespace(on_time=1000.0, off_time=1000.1)
    assert run_drive(node)
    assert node._replay_failed is True and node.replay_finished.is_set()
    assert any('could not write the trace summary' in text for text in node.logger.errors)


def test_shutdown_waits_for_the_scheduler_before_taking_the_node_down_and_closes_the_trace():
    events = []

    class Base:
        def destroy_node(self):
            events.append('destroyed')

    node = lift(REPLAY, 'ReplayTrackerNode', 'destroy_node', base=Base, threading=threading)()
    node._replay_trace = Trace()
    node._replay_stop = threading.Event()

    def scheduler():
        node._replay_stop.wait(timeout=5)
        time.sleep(0.3)                        # its own teardown takes a moment
        events.append('scheduler done')

    node._replay_driver = threading.Thread(target=scheduler)
    node._replay_driver.start()
    time.sleep(0.05)
    node.destroy_node()
    assert events == ['scheduler done', 'destroyed']           # never ON/OFF on a node being taken down
    assert node._replay_trace.closed
    node._replay_driver.join(timeout=5)
    node.destroy_node()                                        # twice is harmless
    assert events == ['scheduler done', 'destroyed', 'destroyed']


def test_issue_trigger_sends_a_header_with_the_recorded_time_and_the_name():
    class Header:
        def __init__(self):
            self.stamp, self.frame_id = None, None

    class Time:
        def __init__(self, seconds):
            self.seconds = seconds

        def to_msg(self):
            return self.seconds

    class Base:
        def __init__(self):
            self.received = []

        def tracker_trigger_callback(self, message):
            self.received.append((message.frame_id, message.stamp))

    node = lift(REPLAY, 'ReplayTrackerNode', '_issue_trigger', base=Base, Header=Header,
                Time=Time)()
    node._issue_trigger('ON', 1798001358.003933)
    node._issue_trigger('OFF', 1798001371.634278)
    assert node.received[0][0] == 'ON' and node.received[1][0] == 'OFF'
    assert node.received[0][1] == pytest.approx(1798001358.003933, abs=1e-6)
    assert node.received[1][1] == pytest.approx(1798001371.634278, abs=1e-6)


def test_replay_parameters_are_the_names_the_launch_file_sets():
    replay_tracker_node = replay_module()
    assert set(replay_tracker_node.REPLAY_PARAMETERS) == {
        'replay.video', 'replay.bag', 'replay.rate', 'replay.frame_stride', 'replay.start_offset',
        'replay.duration', 'replay.lead', 'replay.exit_on_finish', 'replay.trace',
        'replay.video_start_time', 'replay.intrinsics', 'replay.pose_pairing'}
    defaults = replay_tracker_node.REPLAY_PARAMETERS
    assert isinstance(defaults['replay.lead'], float) and isinstance(defaults['replay.frame_stride'], int)
    assert isinstance(defaults['replay.exit_on_finish'], bool) and defaults['replay.intrinsics'] == 'session'
    assert defaults['replay.pose_pairing'] == 'slerp'
