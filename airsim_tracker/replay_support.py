# -*- coding: utf-8 -*-
"""Pieces of the recorded-video replay that are neither ROS nodes nor GPU code.

- PoseTimeline: the camera rotation at any recorded time, from the /fpv/gimbal stream of a bag.
- plan_replay: when the tracker is switched on and off around a piece of video.
- load_replay_bag: reads /fpv/gimbal and /fpv/tracker_trigger out of a ROS 2 bag.
- YoloEventSpy: stands in for the tracker node's shared_data and notes every detector job.
- TraceWriter: the JSONL record of a replay.
"""
import bisect
import json
import math
import os
from collections import deque
import time

import numpy as np
from scipy.spatial.transform import Rotation


class ReplayError(RuntimeError):
    """The replay cannot be set up from what was given."""


def slerp(first, second, alpha):
    """Shortest-arc interpolation between two unit quaternions (x, y, z, w)."""
    second = np.asarray(second, dtype=float)
    cosine = float(np.dot(first, second))
    if cosine < 0.0:
        second, cosine = -second, -cosine
    if cosine > 0.9995:
        blended = first + alpha * (second - first)
        return blended / np.linalg.norm(blended)
    angle = math.acos(min(1.0, cosine))
    return (math.sin((1.0 - alpha) * angle) * first +
            math.sin(alpha * angle) * second) / math.sin(angle)


class PoseTimeline:
    """Camera rotations (camera FLU -> world) stamped on the recorded time axis.

    pose_at(t) interpolates between the two neighbouring samples while they are close enough
    (max_gap) and otherwise takes the nearer one, however far away it is: that is what the
    on-board tracker does, and any real rotation beats the identity, whose sudden use would look
    like a jump of the target to the tracker. The distance to the nearest sample comes back with
    the rotation; the replay withholds the line of sight when it exceeds max_gap. None is
    returned only when there are no samples at all.
    """

    def __init__(self, samples=(), max_gap=0.2):
        if not math.isfinite(max_gap) or max_gap <= 0:
            raise ValueError('max_gap must be positive')
        self.max_gap = float(max_gap)
        cleaned = []
        self.rejected = 0
        for stamp, quaternion in samples:
            quaternion = np.asarray(quaternion, dtype=float).reshape(-1)
            norm = float(np.linalg.norm(quaternion))
            if (not math.isfinite(stamp) or quaternion.shape != (4,) or
                    not np.isfinite(quaternion).all() or not 1e-6 < norm < 1e6):
                self.rejected += 1
                continue
            cleaned.append((float(stamp), quaternion / norm))
        cleaned.sort(key=lambda sample: sample[0])
        kept = []
        for sample in cleaned:
            if kept and sample[0] == kept[-1][0]:
                kept[-1] = sample
            else:
                kept.append(sample)
        self.times = np.array([sample[0] for sample in kept], dtype=float)
        self.quaternions = np.array([sample[1] for sample in kept], dtype=float).reshape(-1, 4)

    def __len__(self):
        return len(self.times)

    def pose_at(self, stamp, pairing='slerp'):
        """(3x3 rotation matrix or None, seconds between `stamp` and the nearest sample).

        pairing 'slerp' interpolates between close neighbours (the best estimate of the
        capture-time rotation, which is what the simulator hands out with each image);
        'nearest' always takes the nearest sample, the way the on-board tracker pairs.
        """
        count = len(self.times)
        if count == 0 or not math.isfinite(stamp):
            return None, math.inf
        later = int(np.searchsorted(self.times, stamp, side='right'))
        earlier = later - 1
        if (pairing == 'slerp' and 0 <= earlier < count and later < count
                and self.times[later] - self.times[earlier] <= self.max_gap):
            span = self.times[later] - self.times[earlier]
            alpha = (stamp - self.times[earlier]) / span if span > 0 else 0.0
            quaternion = slerp(self.quaternions[earlier], self.quaternions[later], alpha)
            gap = 0.0
        else:
            candidates = [index for index in (earlier, later) if 0 <= index < count]
            nearest = min(candidates, key=lambda index: abs(self.times[index] - stamp))
            quaternion, gap = self.quaternions[nearest], abs(self.times[nearest] - stamp)
        return Rotation.from_quat(quaternion).as_matrix(), gap


class ReplaySchedule:
    """Times on the recorded axis: tracker on, first and last frame, tracker off."""

    #: tracker OFF this long after the last frame when the bag has no OFF trigger to use
    TAIL = 0.5

    def __init__(self, start_time, end_time, on_time, off_time, off_source, lead):
        self.start_time = start_time
        self.end_time = end_time
        self.on_time = on_time
        self.off_time = off_time
        self.off_source = off_source
        self.lead = lead


def plan_replay(times, lead=2.0, start_offset=0.0, duration=0.0, off_trigger=None):
    """Work out the replay window and the ON / OFF times around it.

    `times` are the frame capture times of the whole video, ascending. The tracker is switched
    ON `lead` seconds before the first replayed frame (the engines load and warm up meanwhile;
    0 reproduces a tracker switched on at the first frame). OFF comes at the bag's OFF trigger
    when it falls within half a second (ReplaySchedule.TAIL) after the last frame, else that
    long after the last frame.
    """
    if not times:
        raise ValueError('the video has no frames')
    for name, value in (('lead', lead), ('start_offset', start_offset), ('duration', duration)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be zero or positive')
    first = bisect.bisect_left(times, times[0] + start_offset)
    if first >= len(times):
        raise ValueError('start_offset is past the last frame')
    last = len(times) - 1
    if duration > 0:
        last = max(first, bisect.bisect_right(times, times[first] + duration) - 1)
    start_time, end_time = times[first], times[last]
    on_time = start_time - lead
    off_time, off_source = end_time + ReplaySchedule.TAIL, 'tail'
    # the bag's OFF only when it ends the window: one that came before the window's first
    # frame would switch the tracker off before there is anything to show it
    if off_trigger is not None and start_time <= off_trigger <= off_time:
        off_time, off_source = float(off_trigger), 'bag'
    return ReplaySchedule(start_time, end_time, on_time, off_time, off_source, lead)


GIMBAL_TOPIC, TRIGGER_TOPIC = '/fpv/gimbal', '/fpv/tracker_trigger'
GIMBAL_TYPE, TRIGGER_TYPE = 'sensor_msgs/msg/Imu', 'std_msgs/msg/Header'


def _resolve_bag(bag):
    """(uri, storage id) of a bag given as its directory or as its storage file."""
    if os.path.isdir(bag):
        metadata = os.path.join(bag, 'metadata.yaml')
        storage_id = ''
        if os.path.isfile(metadata):
            import yaml
            with open(metadata) as stream:
                document = yaml.safe_load(stream) or {}
            storage_id = str(document.get('storage_identifier', '') or '')
        return bag, storage_id
    if not os.path.isfile(bag):
        raise ReplayError(f'bag {bag} does not exist')
    return bag, {'.db3': 'sqlite3', '.mcap': 'mcap'}.get(os.path.splitext(bag)[1], '')


def load_replay_bag(bag):
    """Read what the replay needs from a ROS 2 bag.

    Returns ((stamp, quaternion) samples of /fpv/gimbal, [(stamp, frame_id)] triggers of
    /fpv/tracker_trigger). A bag without /fpv/gimbal, or with either topic under another
    type, is refused; without /fpv/tracker_trigger there are simply no triggers (OFF then
    follows the last frame).
    """
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Header

    uri, storage_id = _resolve_bag(bag)
    reader = rosbag2_py.SequentialReader()
    try:
        reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id=storage_id),
                    rosbag2_py.ConverterOptions('cdr', 'cdr'))
    except Exception as error:  # rosbag2 raises plain RuntimeError/PersistenceException
        raise ReplayError(f'cannot open bag {bag}: {error}') from error
    types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    if types.get(GIMBAL_TOPIC) != GIMBAL_TYPE:      # missing is as useless as the wrong type
        raise ReplayError(
            f'{bag}: {GIMBAL_TOPIC} is {types.get(GIMBAL_TOPIC)!r}, expected {GIMBAL_TYPE}. '
            'Without the camera poses the boxes get no line of sight and no rotation '
            'compensation, so a bag without them is not accepted.')
    if TRIGGER_TOPIC in types and types[TRIGGER_TOPIC] != TRIGGER_TYPE:
        raise ReplayError(
            f'{bag}: {TRIGGER_TOPIC} is {types[TRIGGER_TOPIC]!r}, expected {TRIGGER_TYPE}')
    poses, triggers = [], []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == GIMBAL_TOPIC:
            message = deserialize_message(data, Imu)
            stamp = message.header.stamp
            orientation = message.orientation
            poses.append((stamp.sec + stamp.nanosec * 1e-9,
                          (orientation.x, orientation.y, orientation.z, orientation.w)))
        elif topic == TRIGGER_TOPIC:
            message = deserialize_message(data, Header)
            triggers.append((message.stamp.sec + message.stamp.nanosec * 1e-9, message.frame_id))
    reader.close()
    return poses, triggers


#: settings of the on-board tracker (as `tracker.<name>` in session.json) that are compared with
#: the replay, or - the models - just recorded
BOARD_TRACKER_SETTINGS = (
    'yolo_engine', 'yolo_conf_threshold', 'yolo_nms_threshold', 'yolo_interval',
    'iou_reset_threshold', 'iou_calibrate_threshold', 'lost_max_count', 'max_position_jump',
    'max_size_jump_ratio', 'max_box_area_ratio', 'enable_dcf', 'dcf_fixed_template',
    'dcf_learning_rate', 'dcf_lambda', 'dcf_psr_thresh',
    'nano_template_backbone', 'nano_search_backbone', 'nano_head')
#: where the node calls a setting by another name
NODE_NAMES = {'tracking_roi_scale_factor': 'roi_scale_factor', 'yolo_target_class_id': 'target_class_id'}
#: what is only reported: a file name says which model ran, it cannot be compared
BOARD_MODELS = ('yolo_engine', 'nano_template_backbone', 'nano_search_backbone', 'nano_head')


def recording_session(video_path):
    """What drone_tracker wrote into session.json next to a recording: {key: text}.

    The file sits next to the video (or one directory up when the video was copied out on its
    own). Its identity block holds the camera intrinsics (camera.fx, camera.cx, ...) and the
    tracker settings (tracker.yolo_conf_threshold, ...) of the flight, as `key=value` lines.
    {} when there is none.
    """
    directory = os.path.dirname(os.path.abspath(video_path))
    for candidate in (directory, os.path.dirname(directory)):
        path = os.path.join(candidate, 'session.json')
        if not os.path.isfile(path):
            continue
        try:
            with open(path) as stream:
                document = json.load(stream)
        except (OSError, ValueError):
            continue
        identity = document.get('identity') if isinstance(document, dict) else None
        if not isinstance(identity, str):
            continue
        values = {}
        for line in identity.splitlines():
            name, separator, text = line.partition('=')
            # "tracker.yolo_engine path=... sha256=..." is a report about the file, not a setting
            if separator and name.strip() and ' ' not in name.strip():
                values[name.strip()] = text.strip()
        return values
    return {}


def board_tracker_settings(session):
    """{setting: text} the on-board tracker ran with, as far as the recording says; settings the
    node names differently are stored under the node's name."""
    settings = {name: session['tracker.' + name] for name in BOARD_TRACKER_SETTINGS
                if 'tracker.' + name in session}
    for board_name, node_name in NODE_NAMES.items():
        if 'tracker.' + board_name in session:
            settings[node_name] = session['tracker.' + board_name]
    return settings


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def differing_settings(board, current):
    """[(setting, on-board text, replay value)] the two trackers do not run with the same way.

    Numbers and booleans are compared as values ('0.500000' equals 0.5, 'false' equals False).
    Model files are not compared, only named."""
    differences = []
    for name, text in board.items():
        if name not in current or name in BOARD_MODELS:
            continue
        mine = current[name]
        if isinstance(mine, bool):
            same = str(text).strip().lower() == str(mine).lower()
        elif isinstance(mine, (int, float)):
            theirs = _number(text)
            same = theirs is not None and math.isclose(theirs, float(mine), rel_tol=1e-9, abs_tol=1e-12)
        else:
            same = str(text) == str(mine)
        if not same:
            differences.append((name, text, mine))
    return differences


def bag_source_revision(bag):
    """The on-board software revision a bag's own session.json names (its recorder writes one
    next to the storage file), or None."""
    directory = bag if os.path.isdir(bag) else os.path.dirname(os.path.abspath(bag))
    path = os.path.join(directory, 'session.json')
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as stream:
            document = json.load(stream)
        revision = document['configuration']['source_revision']
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return str(revision) if revision else None


def resolve_bag(bag):
    """(uri, storage id) of a bag given as its directory or its storage file."""
    return _resolve_bag(bag)


class YoloEventSpy(dict):
    """Stands in for the tracker node's shared_data and notes every detector job.

    The main loop flags a frame for the detector thread with process_new_frame=True and the
    thread flags the result with detection_ready=True, both under the dict's lock. The thread
    takes the jobs in order, and the loop may hand in the next one while the thread is still on
    the previous (one in flight, one waiting): so each result goes with the oldest request
    asked for so far. Each pair becomes one event in `events` (a deque, safe to drain from
    another thread).
    """

    def __init__(self, original, wall=time.perf_counter):
        super().__init__(original)
        self._wall = wall
        self._requests = deque()
        self.events = deque()

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if key == 'process_new_frame' and value:
            self._requests.append((self._wall(), self.get('frame_id'), self.get('roi_info')))
        elif key == 'detection_ready' and value:
            # The thread answers a job with its frame id. Without a match (the thread died on
            # this job) what is in new_detections is the previous job's, or nothing.
            answered = bool(self._requests) and self.get('processed_frame_id') == self._requests[0][1]
            requested, frame_id, roi = self._requests.popleft() if self._requests else (None, None, None)
            if requested is not None:
                self.events.append({
                    'requested': requested, 'done': self._wall(),
                    'frame_id': frame_id, 'roi': roi,
                    'detections': self.get('new_detections') if answered else None,
                    'completed': answered})


def names_not_declared(names, declared):
    """Names that are not declared parameters (sorted). ROS 2 ignores overrides of undeclared
    parameters silently, which turns a mistyped parameter name into a run that tests nothing."""
    return sorted(name for name in names if name not in declared)


def json_default(value):
    """How json.dumps() writes numpy values and anything else it does not know."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


class TraceWriter:
    """Appends JSON lines to the trace file, each one written through (a replay in progress can
    be followed with tail -f, and an interrupted replay keeps what it had)."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._handle = open(path, 'w')
        self.records = 0

    def write(self, record):
        self._handle.write(json.dumps(record, separators=(',', ':'), default=json_default) + '\n')
        self._handle.flush()
        self.records += 1

    def close(self):
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()
