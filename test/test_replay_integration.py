"""The replay node end to end, on the CPU: ROS, threads, schedule and trace are the real ones,
the three GPU pieces (CUDA context, NanoTrack engines, TensorRT detector) are stand-ins.

Opt in with AIRSIM_TRACKER_REPLAY_INTEGRATION=1. The tests start ROS nodes - the replay node as
a child process and a small observer in the test - on a private domain with discovery limited to
localhost, so they never meet a simulator or a vehicle; they need neither a GPU nor TensorRT.
"""
import json
import math
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(
    os.environ.get('AIRSIM_TRACKER_REPLAY_INTEGRATION') != '1',
    reason='starts ROS nodes: opt in with AIRSIM_TRACKER_REPLAY_INTEGRATION=1')

ARTIST = 1798001360003933            # first frame capture time, microseconds
FRAMES, FPS = 40, 25
FRAME_US = 1_000_000 // FPS
BOX = [20, 10, 8, 8]                 # x, y, w, h of the bright square in the synthetic video

# The replay node with its CUDA context, tracker and detector thread replaced. The detector
# stand-in keeps the base class's handshake with the frame loop (shared_data) and answers every
# job with the square's box.
STAND_IN = textwrap.dedent('''
    import os, sys, time
    import airsim_tracker.replay_tracker_node as replay
    import airsim_tracker.airsim_tracker_node as base

    class Context:
        def pop(self):
            pass

    class Device:
        def make_context(self):
            return Context()

    class Cuda:
        @staticmethod
        def init():
            pass
        Device = staticmethod(lambda index: Device())

    class Tracker:
        tracker_type = 'nanotrack'

        def __init__(self, **kwargs):
            self.box = None

        def initialize(self, frame, box):
            self.box = tuple(box)
            return True

        def update(self, frame):
            return True, self.box

    def detector(engine_path, *args):
        shared = base.shared_data
        if os.environ['STAND_IN_FAIL']:
            with shared['lock']:
                shared['trt_thread_dead'] = True
            return
        while not shared['exit_event'].is_set():
            with shared['lock']:                     # look, then let go of the lock: the frame
                job = shared['process_new_frame']   # loop takes the same lock several times a frame
                if job:
                    frame_id = shared['frame_id']
                    shared['process_new_frame'] = False
                    shared['idle'] = False
            if not job:
                time.sleep(0.001)
                continue
            time.sleep(0.004)                        # a detector's latency, in wall time
            with shared['lock']:
                shared['new_detections'] = [[20, 10, 8, 8]]
                shared['processed_frame_id'] = frame_id
                shared['detection_ready'] = True
                shared['idle'] = True

    replay.cuda, replay.TrackerWrapper, base.trt_worker = Cuda(), Tracker, detector
    sys.exit(replay.main(['--ros-args'] + sys.argv[1:]))
''')


def make_video(tmp_path):
    import cv2
    images = tmp_path / 'images'
    images.mkdir()
    for index in range(FRAMES):
        frame = np.full((48, 64), 40, np.uint8)
        frame[BOX[1]:BOX[1] + BOX[3], BOX[0]:BOX[0] + BOX[2]] = 255
        assert cv2.imwrite(str(images / ('%03d.jpg' % index)), frame)
    video = str(tmp_path / 'clip.mov')
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-framerate', str(FPS),
                    '-i', str(images / '%03d.jpg'), '-c:v', 'copy', '-metadata', 'artist=%d' % ARTIST,
                    video], check=True)
    return video


def frame_time(index):
    return (ARTIST + index * FRAME_US) * 1e-6          # microseconds to seconds


@pytest.fixture
def domain():
    """A ROS domain of this test run's own, on localhost."""
    value = os.environ.get('REPLAY_TEST_DOMAIN') or str(150 + os.getpid() % 60)   # several runs may go side by side
    assert 0 <= int(value) <= 232
    previous = {name: os.environ.get(name) for name in
                ('ROS_DOMAIN_ID', 'ROS_AUTOMATIC_DISCOVERY_RANGE', 'ROS_LOCALHOST_ONLY')}
    os.environ['ROS_DOMAIN_ID'] = value
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.environ.pop('ROS_LOCALHOST_ONLY', None)
    yield value
    for name, old in previous.items():
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def parameters(video, tmp_path, **overrides):
    values = {
        'replay.video': video, 'replay.lead': 1.0, 'replay.trace': str(tmp_path / 'trace.jsonl'),
        'trt_engine_path': video, 'nanotrack_backbone': video, 'nanotrack_head': video,
        'show_video': False, 'profile': False,
    }
    values.update(overrides)
    return ['--ros-args'] + [item for name, value in values.items()
                             for item in ('-p', '%s:=%s' % (name, value))]


class Replay:
    """A run of the replay node, with an observer on its topics."""

    def __init__(self, arguments, fail_detector=False):
        self.trace = next(argument.split(':=', 1)[1] for index, argument in enumerate(arguments)
                          if index and arguments[index - 1] == '-p' and argument.startswith('replay.trace:='))
        self.boxes, self.lines_of_sight, self.states = [], [], []
        self.intrusion = []
        environment = dict(os.environ, STAND_IN_FAIL='1' if fail_detector else '')
        environment['PYTHONPATH'] = str(ROOT) + os.pathsep + environment.get('PYTHONPATH', '')
        self.process = subprocess.Popen([sys.executable, '-c', STAND_IN, *arguments],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, env=environment)

    def watch(self, node):
        from geometry_msgs.msg import TwistStamped
        from std_msgs.msg import Int8
        from vision_msgs.msg import Detection2D
        stamp = lambda message: message.header.stamp.sec * 10**9 + message.header.stamp.nanosec  # noqa: E731
        node.create_subscription(Detection2D, '/fpv/target_bbox',
                                 lambda message: self.boxes.append((stamp(message), message.header.frame_id,
                                                                    message.id, message.bbox.center.position.x,
                                                                    message.bbox.center.position.y,
                                                                    message.bbox.size_x)), 10)
        node.create_subscription(TwistStamped, '/fpv/target_los',
                                 lambda message: self.lines_of_sight.append(
                                     (stamp(message), message.header.frame_id,
                                      message.twist.linear.y, message.twist.linear.z)), 10)
        node.create_subscription(Int8, '/fpv/tracker_state',
                                 lambda message: self.states.append(message.data), 10)

    def wait(self):
        out, err = self.process.communicate(timeout=60)
        return self.process.returncode, out, err

    def records(self):
        return [json.loads(line) for line in Path(self.trace).read_text().splitlines()]


@pytest.fixture
def observer(domain):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Header
    rclpy.init(args=[])
    node = Node('replay_test_observer')
    holder = []

    triggers = node.create_publisher(Header, '/fpv/tracker_trigger', 10)

    def watch(replay):
        replay.watch(node)
        seen = time.time()
        while node.count_publishers('/fpv/target_bbox') < 1 or node.count_publishers('/fpv/target_los') < 1:
            # the replay starts in the background; wait until it is known here (a fixed sleep
            # lost the first messages once in ~25 runs when the machine was busy)
            if time.time() - seen > 10.0 or replay.process.poll() is not None:
                raise AssertionError('the replay node was not discovered')
            time.sleep(0.02)
        intrusion = []                     # what a live operator might publish into the domain
        while True:                          # spin
            rclpy.spin_once(node, timeout_sec=0.02)
            # once boxes flow the tracker is on: an OFF must not stop it, nor an ON restart it
            if not intrusion and len(replay.boxes) >= 10:
                for kind in ('OFF', 'OFF'):
                    message = Header()
                    message.frame_id = kind
                    triggers.publish(message)
                intrusion.append(time.time())
            elif intrusion and len(intrusion) == 1 and time.time() - intrusion[0] > 0.3:
                message = Header()
                message.frame_id = 'ON'
                triggers.publish(message)
                intrusion.append(time.time())
            if replay.process.poll() is not None:
                break
        replay.intrusion = intrusion
        deadline = time.time() + 2.0          # drain what is still in flight
        while time.time() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        return replay.wait()

    holder.append(watch)
    yield watch
    node.destroy_node()
    rclpy.shutdown()


def test_every_frame_is_replayed_with_its_exact_stamp_and_a_final_no_target(tmp_path, observer):
    video = make_video(tmp_path)
    replay = Replay(parameters(video, tmp_path))
    code, out, err = observer(replay)
    assert code == 0, err + out
    assert 'Traceback' not in err
    assert 'no session.json next to' in err             # said once; the synthetic clip has none
    assert len(replay.intrusion) == 2                   # OFF, OFF, then ON were published while it ran
    assert 'Tracker Stopped' not in err + out           # and did nothing: the node subscribes to nothing
    records = replay.records()
    header, frames, summary = records[0], [r for r in records if r['type'] == 'frame'], records[-1]
    assert header['type'] == 'header' and header['parameters']['replay.video'] == video
    assert header['intrinsics_source'] == 'camera.fov_deg'      # no session.json next to this clip
    assert (header['width'], header['height'], header['frames']) == (64, 48, FRAMES)
    assert header['focal_length_px'] == pytest.approx(64 * 0.5 / np.tan(np.radians(72) / 2))
    assert summary['type'] == 'summary' and summary['error'] is None
    assert (summary['processed'], summary['skipped'], summary['undelivered']) == (FRAMES, 0, 0)
    assert [frame['frame'] for frame in frames] == list(range(FRAMES))
    assert [round(frame['t'] * 1e6) for frame in frames] == [ARTIST + index * FRAME_US for index in range(FRAMES)]
    # the detector stand-in finds the square on the first job; from then on boxes are published
    tracking = [frame for frame in frames if frame['bbox']]
    assert len(tracking) >= FRAMES - 3 and frames[0]['tracking'] is False
    assert all(frame['tracking'] for frame in frames[len(frames) - len(tracking):])
    assert {tuple(frame['bbox']) for frame in tracking} == {(20.0, 10.0, 8.0, 8.0)}   # x, y, w, h
    assert all(frame['pose'] is False for frame in frames)          # no bag: no camera pose
    assert tracking[0]['reanchored'] is True                        # the first box is a re-anchor
    assert not any(frame['reanchored'] for frame in tracking[1:])
    assert all(frame['published'] for frame in frames) and all(frame['bbox'] is None for frame in frames[:len(frames) - len(tracking)])
    assert max(frame['wait_ms'] for frame in frames) > 5            # frames were waited for
    jobs = [record for record in records if record['type'] == 'yolo']
    assert len(jobs) >= 2 and all(job['detections'] == [[20, 10, 8, 8]] for job in jobs)   # the stand-in always finds it
    assert all(job['completed'] for job in jobs) and all(job['latency_ms'] > 2 for job in jobs)
    assert summary['yolo_detections'] == len(jobs) and summary['yolo_jobs'] == len(jobs)
    assert summary['warmup_ms'] > 0.0 and 'engines loaded and warmed up' in err + out
    assert summary['records'] == len(records) and records[-1] is summary
    # on the wire: the boxes carry the frames' capture times to the microsecond
    stamped = [box for box in replay.boxes if box[1] == 'camera_frame']
    assert len(stamped) >= FRAMES - 4
    # (computed in integers: float seconds would not be exact to the microsecond at this size)
    assert {box[0] for box in stamped} == {(ARTIST + index * FRAME_US) * 1000
                                           for index in range(FRAMES - len(stamped), FRAMES)}
    assert all(abs(box[3] - 24.0) < 0.5 and abs(box[4] - 14.0) < 0.5 for box in stamped)
    assert sum(box[2] == 'reanchored' for box in stamped) == 1     # the first box is a re-anchor
    # and the replay ends like a flight: "no target", half a second after the last frame
    last = replay.boxes[-1]
    tail_ns = (ARTIST + (FRAMES - 1) * FRAME_US + 500_000) * 1000
    assert last[1] == '' and 0 <= last[0] - tail_ns < 20_000_000
    assert all(line[1] == '' for line in replay.lines_of_sight)
    assert replay.states[:3] == [0, 1, 2]                        # detecting, target found, tracking


def test_with_a_bag_the_pose_the_line_of_sight_and_the_off_time_come_from_it(tmp_path, observer):
    video = make_video(tmp_path)
    bag = str(tmp_path / 'bag')
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Header
    import rosbag2_py
    from rclpy.serialization import serialize_message
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for name, kind in (('/fpv/gimbal', 'sensor_msgs/msg/Imu'), ('/fpv/tracker_trigger', 'std_msgs/msg/Header')):
        writer.create_topic(rosbag2_py.TopicMetadata(
            id=0, name=name, type=kind, serialization_format='cdr'))

    def stamp_of(seconds):
        from builtin_interfaces.msg import Time as TimeMsg
        whole = int(seconds)
        return TimeMsg(sec=whole, nanosec=int(round((seconds - whole) * 1e9)))

    for index in range(FRAMES * 2 + 10):
        seconds = frame_time(0) - 0.1 + index * 0.02
        message = Imu()
        message.header.stamp = stamp_of(seconds)
        message.orientation.w = 1.0
        writer.write('/fpv/gimbal', serialize_message(message), int(seconds * 1e9))
    off_time = frame_time(FRAMES - 1) + 0.1
    for kind, seconds in (('ON', frame_time(0) - 0.5), ('OFF', frame_time(0) - 0.3),   # an earlier OFF
                          ('ON', frame_time(0) - 0.2), ('OFF', off_time)):
        message = Header()
        message.stamp = stamp_of(seconds)
        message.frame_id = kind
        writer.write('/fpv/tracker_trigger', serialize_message(message), int(seconds * 1e9))
    writer.close()

    replay = Replay(parameters(video, tmp_path, **{'replay.bag': bag}))
    code, out, err = observer(replay)
    assert code == 0, err + out
    records = replay.records()
    header, frames, summary = records[0], [r for r in records if r['type'] == 'frame'], records[-1]
    assert header['gimbal_samples'] == FRAMES * 2 + 10
    assert (header['schedule']['off_source'], header['schedule']['off_time']) == ('bag', off_time)
    assert all(frame['pose'] for frame in frames)
    assert summary['processed'] == FRAMES
    sight = [line for line in replay.lines_of_sight if line[1]]
    assert len(sight) >= FRAMES - 4
    # issued when the replay clock reaches it (not before it)
    assert 0 <= replay.boxes[-1][0] - int(off_time * 1e9) < 20_000_000
    # the line of sight of the box (centre (24, 14) in a 64x48 image) with the recording's focal length
    focal = header['focal_length_px']
    import math
    sight = [line for line in replay.lines_of_sight if line[1]][5]
    assert sight[3] == pytest.approx(math.atan2(8.0 / focal, 1.0), abs=2e-3)                 # yaw
    assert sight[2] == pytest.approx(-math.atan2(10.0 / focal, math.hypot(1.0, 8.0 / focal)), abs=2e-3)   # pitch


def test_a_detector_that_keeps_dying_ends_the_replay_as_a_failure(tmp_path, observer):
    video = make_video(tmp_path)
    replay = Replay(parameters(video, tmp_path, **{'replay.lead': 0.3}), fail_detector=True)
    code, out, err = observer(replay)
    assert code == 1
    summary = replay.records()[-1]
    assert summary['type'] == 'summary' and 'detector thread died 3 times' in summary['error']
    assert summary['detector_deaths'] == 3 and summary['processed'] == 3
    # what went out were the base class's 'no target' messages of its detecting phase, nothing else
    assert replay.boxes and all(box[1] == '' for box in replay.boxes)


def test_an_interrupted_replay_ends_promptly_and_quietly(tmp_path, domain):
    video = make_video(tmp_path)
    # a slow replay that would take half a minute
    replay = Replay(parameters(video, tmp_path, **{'replay.lead': 0.3, 'replay.rate': 0.1}))
    deadline = time.time() + 20
    while time.time() < deadline:
        if replay.process.poll() is not None:
            raise AssertionError('the replay ended by itself')
        if replay.trace and Path(replay.trace).exists() and \
                sum(1 for line in Path(replay.trace).read_text().splitlines()
                    if '"type":"frame"' in line) >= 3:
            break
        time.sleep(0.05)
    else:
        raise AssertionError('the replay never processed a frame')
    replay.process.send_signal(signal.SIGINT)
    out, err = replay.process.communicate(timeout=10)
    assert replay.process.returncode == 0, err + out
    assert 'Traceback' not in err
    assert all(record['type'] != 'summary' for record in replay.records())   # stopped, not finished


def test_with_a_stride_the_frames_in_between_are_not_missed(tmp_path, domain):
    video = make_video(tmp_path)
    replay = Replay(parameters(video, tmp_path, **{'replay.lead': 0.3, 'replay.frame_stride': 2}))
    code, out, err = replay.wait()
    assert code == 0, err + out
    records = replay.records()
    frames = [record for record in records if record['type'] == 'frame']
    summary = records[-1]
    assert [frame['frame'] for frame in frames] == list(range(0, FRAMES, 2))
    assert (summary['processed'], summary['skipped'], summary['undelivered']) == (FRAMES // 2, 0, 0)
    assert records[0]['stride'] == 2 and records[0]['rate'] == 1.0
    assert records[0]['session_found'] is False and records[0]['pose_pairing'] == 'slerp'


def write_session(tmp_path, identity):
    (tmp_path / 'session.json').write_text(json.dumps({'identity': identity}))


SHORT = {'replay.lead': 0.3, 'replay.duration': 0.3}       # eight frames: about a second per run


def test_the_recording_session_sets_the_intrinsics_and_names_the_on_board_tracker(tmp_path, domain):
    video = make_video(tmp_path)
    write_session(tmp_path, 'camera.fx=46.2\ncamera.cx=32\ncamera.cy=24\n'
                           'mv_camera.width_px=64\nmv_camera.height_px=48\n'
                           'tracker.yolo_conf_threshold=0.900000\ntracker.enable_dcf=true\n'
                           'tracker.tracking_roi_scale_factor=2.000000\ntracker.yolo_engine=/x/fine.rknn\n')
    replay = Replay(parameters(video, tmp_path, **SHORT))
    code, out, err = replay.wait()
    assert code == 0, err + out
    header = replay.records()[0]
    # 46.2 against the 44.04 that camera_fov_deg gives: 5 % apart, the recording wins
    assert header['focal_length_px'] == pytest.approx(46.2) and header['intrinsics_source'] == 'session.json'
    assert header['session_found'] is True
    assert header['on_board_tracker']['yolo_conf_threshold'] == '0.900000'
    assert header['on_board_tracker']['roi_scale_factor'] == '2.000000'
    assert 'yolo_conf_threshold=0.900000 (replay 0.4)' in err + out and 'detector fine.rknn' in err + out
    assert 'not a like-for-like reference' in err + out


def test_intrinsics_from_fov_when_asked_or_when_the_recording_has_no_usable_focal_length(tmp_path, domain):
    video = make_video(tmp_path)
    write_session(tmp_path, 'camera.fx=46.2\ntracker.yolo_interval=4\n')
    from_fov = 64 * 0.5 / math.tan(math.radians(72) / 2)
    replay = Replay(parameters(video, tmp_path, **SHORT, **{'replay.intrinsics': 'fov', 'yolo_interval': 4}))
    code, out, err = replay.wait()
    assert code == 0, err + out
    header = replay.records()[0]
    assert header['focal_length_px'] == pytest.approx(from_fov) and header['intrinsics_source'] == 'camera.fov_deg'
    assert 'ran the compared settings the same way' in err + out       # interval 4 on both sides
    write_session(tmp_path, 'camera.fx=-5\n')                          # not a focal length
    replay = Replay(parameters(video, tmp_path, **SHORT))
    code, out, err = replay.wait()
    assert code == 0, err + out
    header = replay.records()[0]
    assert header['focal_length_px'] == pytest.approx(from_fov) and header['intrinsics_source'] == 'camera.fov_deg'
    write_session(tmp_path, 'camera.fx=46.2\nmv_camera.width_px=320\n')
    replay = Replay(parameters(video, tmp_path, **SHORT))
    code, out, err = replay.wait()
    assert code == 0 and 'mv_camera.width_px=320, but the video is 64x48' in err + out, err + out


def test_a_video_start_time_re_times_the_frames(tmp_path, domain):
    video = make_video(tmp_path)
    start = 1798000000.0
    replay = Replay(parameters(video, tmp_path, **SHORT, **{'replay.video_start_time': start}))
    code, out, err = replay.wait()
    assert code == 0, err + out
    records = replay.records()
    header, frames = records[0], [record for record in records if record['type'] == 'frame']
    # absolute times: an absolute tolerance (the default relative one is half an hour here)
    assert header['schedule']['start_time'] == pytest.approx(start, abs=1e-6)
    assert header['schedule']['on_time'] == pytest.approx(start - SHORT['replay.lead'], abs=1e-6)
    assert [round(frame['t'] * 1e6) for frame in frames] == [int(start * 1e6) + index * 40000 for index in range(8)]


@pytest.mark.parametrize('override, message', [
    ({'replay.rate': 0.0}, 'replay.rate must be positive'),
    ({'replay.frame_stride': 0}, 'replay.frame_stride must be at least 1'),
    ({'tracker_type': 'csrt'}, "replay supports tracker_type 'nanotrack' only"),
    ({'trt_engine_path': '/nowhere/model.engine'}, 'trt_engine_path /nowhere/model.engine does not exist'),
    ({'replay.intrinsics': 'either'}, "replay.intrinsics must be 'session' or 'fov'"),
    ({'replay.pose_pairing': 'both'}, "replay.pose_pairing must be 'slerp' or 'nearest'"),
])
def test_settings_that_cannot_be_replayed_are_refused_before_the_tracker_starts(tmp_path, domain, override, message):
    video = make_video(tmp_path)
    code, out, err = Replay(parameters(video, tmp_path, **SHORT, **override)).wait()
    assert code == 2 and message in err


def test_the_node_stays_up_after_the_replay_when_asked_to(tmp_path, domain):
    video = make_video(tmp_path)
    replay = Replay(parameters(video, tmp_path, **SHORT, **{'replay.exit_on_finish': False}))
    deadline = time.time() + 20
    while time.time() < deadline:
        if replay.trace and Path(replay.trace).exists() and \
                any(record['type'] == 'summary' for record in replay.records()):
            break
        time.sleep(0.05)
    else:
        raise AssertionError('the replay never finished')
    time.sleep(1.0)
    assert replay.process.poll() is None                 # finished, and still there
    replay.process.send_signal(signal.SIGINT)
    out, err = replay.process.communicate(timeout=10)
    assert replay.process.returncode == 0 and 'Traceback' not in err, err + out


def test_a_replay_that_starts_in_the_middle_of_the_clip_seeks_the_decoder(tmp_path, domain):
    video = make_video(tmp_path)
    replay = Replay(parameters(video, tmp_path, **{'replay.lead': 0.3, 'replay.start_offset': 0.8}))
    code, out, err = replay.wait()
    assert code == 0, err + out
    assert 'decoder sought to frame 20 of the recording (0.800 s in)' in err + out
    records = replay.records()
    frames = [record for record in records if record['type'] == 'frame']
    summary = records[-1]
    assert [frame['frame'] for frame in frames] == list(range(20, FRAMES))
    assert (summary['frames'], summary['processed'], summary['skipped'], summary['undelivered']) == (FRAMES - 20, FRAMES - 20, 0, 0)


def test_a_mistyped_parameter_stops_the_replay_before_it_starts(tmp_path, domain):
    video = make_video(tmp_path)
    code, out, err = Replay(parameters(video, tmp_path, **{'replay.vedio': video})).wait()
    assert code == 2 and 'unknown parameter(s): replay.vedio' in err


def test_a_video_that_does_not_exist_is_reported(tmp_path, domain):
    code, out, err = Replay(parameters('/nowhere/clip.mov', tmp_path)).wait()
    assert code == 2 and 'does not exist' in err
