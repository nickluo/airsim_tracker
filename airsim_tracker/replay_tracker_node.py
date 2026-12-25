# -*- coding: utf-8 -*-
"""Replay a drone_tracker recording (MJPEG video + ROS 2 bag) through the tracker.

The tracker node (AirSimTrackerNode) pulls its images from the simulator. This subclass pulls
them from a recording in drone_tracker's MVVideo format instead, at the pace they were captured,
and supplies each frame with the camera rotation at its capture time from the bag's /fpv/gimbal.
Detection, tracking, filtering and publishing are the base class's own code; only the image
source, the pose and the ON/OFF schedule are replaced, so a replay shows what the node would
have published had it been the tracker on that flight. Nothing in airsim_tracker_node.py is
changed by this.

    ros2 launch airsim_tracker replay_launch.py video:=<recording.mov> bag:=<bag directory>

Every frame the node processes goes into a JSONL trace (frame time, tracker box, published box,
state, detector jobs, timings), together with the node's parameters and what the recording's
session.json says about the camera and the on-board tracker.

Threads, and who may do what:
- main thread: spins ROS and polls `replay_finished`; it alone destroys the node;
- scheduler thread: switches the tracker ON, waits, switches it OFF (trigger ON/OFF headers
  handed straight to the base callback; the node's own /fpv/tracker_trigger subscription is
  removed so that nobody else can), then writes the trace footer;
- frame loop and detector thread: the base class's, started by trigger ON.
"""
import os
import sys
import threading
import time
import traceback

import cv2
import numpy as np
import pycuda.driver as cuda
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.time import Time
from std_msgs.msg import Header

from . import airsim_tracker_node as base_module
from .airsim_tracker_node import AirSimTrackerNode, TrackerWrapper
from .replay_support import (
    PoseTimeline, ReplayError, TraceWriter, YoloEventSpy, board_tracker_settings,
    bag_source_revision, differing_settings, load_replay_bag, names_not_declared, plan_replay,
    recording_session)
from .target_los import TargetLosEstimator
from .video_source import PacedFrames, ReplayClock, VideoReader, probe_video

#: replay parameter -> default; the Python type of the default is the ROS parameter type
REPLAY_PARAMETERS = {
    'replay.video': '',                      # recording in MVVideo format
    'replay.bag': '',                        # ROS 2 bag with /fpv/gimbal and /fpv/tracker_trigger
    'replay.rate': 1.0,                      # playback rate
    'replay.frame_stride': 1,                # deliver every n-th frame (2 = a 60 fps video at 30 fps)
    'replay.start_offset': 0.0,              # seconds of video to skip
    'replay.duration': 0.0,                  # seconds to replay, 0 = to the end
    'replay.lead': 2.0,                      # tracker ON this long before the first frame
    'replay.exit_on_finish': True,           # shut the node down after OFF
    'replay.trace': '',                      # JSONL trace file ('' = none)
    'replay.video_start_time': 0.0,          # first-frame time when the video carries none
    'replay.intrinsics': 'session',          # 'session': the recording's camera.fx wins over camera.fov_deg
    'replay.pose_pairing': 'slerp',          # 'slerp': interpolate /fpv/gimbal; 'nearest': as the on-board tracker
}

#: how often the detector thread may die and be restarted by the frame loop before the replay gives up
MAX_DETECTOR_DEATHS = 3


class QuietAboutThat:
    """A node logger that keeps quiet about errors: see ReplayTrackerNode.get_logger."""

    def __init__(self, logger):
        self.logger = logger

    def __getattr__(self, name):
        return getattr(self.logger, name)

    def error(self, *args, **kwargs):
        return None


class ReplayTrackerNode(AirSimTrackerNode):
    """AirSimTrackerNode running on a recording instead of the simulator."""

    def __init__(self):
        self._replay_declared = set()
        self._replay_frame_pose_valid = False
        self._replay_stop = threading.Event()
        self._replay_quiet_los = False
        self._replay_quiet_logger = None
        super().__init__()
        # The timing bookkeeping the frame loop reads is made at the end of the base preview
        # loop, which start_preview() below leaves immediately: wait for that.
        self.preview_thread.join(timeout=2.0)
        self._init_replay()

    # ---- parameters -------------------------------------------------------------------------------------
    def declare_parameter(self, name, *args, **kwargs):
        self._replay_declared.add(name)
        return super().declare_parameter(name, *args, **kwargs)

    def _refuse_unknown_parameters(self):
        """ROS 2 drops an override of a parameter the node never declared, without a word; a
        mistyped name would otherwise be a run that tests nothing."""
        overrides = getattr(self, '_parameter_overrides', None)   # rclpy keeps them only here
        if isinstance(overrides, dict):
            unknown = names_not_declared(overrides, self._replay_declared)
            if unknown:
                raise ReplayError('unknown parameter(s): ' + ', '.join(unknown))

    def _init_replay(self):
        for name, default in REPLAY_PARAMETERS.items():
            self.declare_parameter(name, default)
        self._refuse_unknown_parameters()

        def value(name):
            return self.get_parameter(name).get_parameter_value()

        config = {
            'video': value('replay.video').string_value,
            'bag': value('replay.bag').string_value,
            'rate': value('replay.rate').double_value,
            'stride': value('replay.frame_stride').integer_value,
            'start_offset': value('replay.start_offset').double_value,
            'duration': value('replay.duration').double_value,
            'lead': value('replay.lead').double_value,
            'exit_on_finish': value('replay.exit_on_finish').bool_value,
            'trace': value('replay.trace').string_value,
            'video_start_time': value('replay.video_start_time').double_value,
            'intrinsics': value('replay.intrinsics').string_value,
            'pose_pairing': value('replay.pose_pairing').string_value,
        }
        if not config['video']:
            raise ReplayError('replay.video is not set')
        if not os.path.isfile(config['video']):
            raise ReplayError(f'video {config["video"]} does not exist')
        if not np.isfinite(config['rate']) or config['rate'] <= 0:
            raise ReplayError('replay.rate must be positive')
        if config['stride'] < 1:
            raise ReplayError('replay.frame_stride must be at least 1')
        if config['intrinsics'] not in ('session', 'fov'):
            raise ReplayError("replay.intrinsics must be 'session' or 'fov'")
        if config['pose_pairing'] not in ('slerp', 'nearest'):
            raise ReplayError("replay.pose_pairing must be 'slerp' or 'nearest'")
        if self.TRACKER_TYPE != 'nanotrack':
            # the frame loop below opens a CUDA context for exactly this tracker
            raise ReplayError("replay supports tracker_type 'nanotrack' only")
        for name in ('trt_engine_path', 'nanotrack_backbone', 'nanotrack_head'):
            # a wrong path would only show as a detector thread that dies on every frame
            path = self.get_parameter(name).get_parameter_value().string_value
            if not os.path.isfile(path):
                raise ReplayError(f'{name} {path} does not exist')

        video = probe_video(config['video'], require_start=config['video_start_time'] <= 0)
        if config['video_start_time'] > 0:
            base_us = int(round(config['video_start_time'] * 1e6))
            times_us = [t - video.times_us[0] + base_us for t in video.times_us]
        else:
            if video.start_time_us is None:
                self.get_logger().warn(
                    'the video carries no start time (container tag artist): its frames are timed '
                    'from zero and cannot be aligned with a bag; set replay.video_start_time')
            times_us = video.times_us

        session = recording_session(video.path)
        self._replay_session_found = bool(session)
        if not session:
            self.get_logger().warn(
                f'no session.json next to {video.path} (or one directory up): the camera comes '
                'from camera.fov_deg alone and the replay is not compared with the settings the '
                'on-board tracker ran. A video copied out of its recording folder has none.')
        for name, actual in (('mv_camera.width_px', video.width), ('mv_camera.height_px', video.height)):
            if name in session and str(actual) != str(session[name]).split('.')[0]:
                self.get_logger().warn(
                    f'the session.json next to the video says {name}={session[name]}, but the video '
                    f'is {video.width}x{video.height}: it may belong to another recording')
        self._set_intrinsics(video, session, config['intrinsics'])

        poses, triggers = load_replay_bag(config['bag']) if config['bag'] else ((), [])
        self._replay_poses = PoseTimeline(poses)
        if not poses:
            self.get_logger().warn(
                'no camera poses (replay.bag not given or empty): no line of sight is published, '
                'and the Kalman filter runs without rotation compensation')
        if self._replay_poses.rejected:
            self.get_logger().warn(f'{self._replay_poses.rejected} invalid gimbal samples dropped')
        offs = [stamp for stamp, kind in triggers if kind == 'OFF']
        times = [t * 1e-6 for t in times_us]
        self._replay_times = times
        try:
            self._replay_schedule = plan_replay(
                times, lead=config['lead'], start_offset=config['start_offset'],
                duration=config['duration'], off_trigger=offs[-1] if offs else None)
        except ValueError as error:
            raise ReplayError(str(error)) from None

        self._replay_video, self._replay_frame_times_us = video, times_us
        self._replay_rate, self._replay_frame_stride = config['rate'], config['stride']
        self._replay_pose_pairing = config['pose_pairing']
        self._replay_exit_on_finish = config['exit_on_finish']
        self._replay_trace = TraceWriter(config['trace']) if config['trace'] else None
        self._warn_if_not_like_the_board(session)

        self._replay_clock = None
        self._replay_source = None
        self._replay_pending = None
        self._replay_frame_index = None
        self._replay_frame_stamp_ns = 0
        self._replay_frame_wait = self._replay_frame_read = 0.0
        self._replay_warmup_ms = None
        self._replay_published = False
        self._replay_last_published = None
        self._replay_last_reanchored = False
        self._replay_frame_index_by_id = {}
        self._replay_proc_ms = []
        self._replay_yolo_jobs = self._replay_yolo_hits = 0
        self._replay_detector_deaths = 0
        self.replay_finished = threading.Event()
        self._replay_work_failed = threading.Event()
        self._replay_work_error = None
        self._replay_failed = False
        self._write_trace_header(session, triggers)

        schedule = self._replay_schedule
        self.get_logger().info(
            f'Replaying {video.width}x{video.height}, {video.frame_count} frames, '
            f'{video.duration:.3f} s; camera {self.cam_focal_length:.2f} px focal length, '
            f'centre ({self.cam_width_px / 2:g}, {self.cam_height_px / 2:g})')
        self.get_logger().info(
            f'{len(self._replay_poses)} gimbal samples from {config["bag"] or "no bag"}; '
            f'ON at {schedule.on_time:.6f}, frames {schedule.start_time:.6f}..'
            f'{schedule.end_time:.6f}, OFF at {schedule.off_time:.6f} ({schedule.off_source}); '
            f'ROS domain {self.context.get_domain_id()}')

        # The scheduler is the only one to switch the tracker: nobody else gets to publish
        # a second ON into this node halfway through the scheduler's own.
        self.destroy_subscription(self.tracker_trigger_sub)
        # The detector thread talks to the frame loop through this dict; the spy notes each job.
        base_module.shared_data = YoloEventSpy(base_module.shared_data)
        self._replay_driver = threading.Thread(target=self._drive, name='replay', daemon=True)
        self._replay_driver.start()

    def _set_intrinsics(self, video, session, source):
        """Image size and focal length of the recording, for the line of sight and for the
        Kalman filter (which the base class builds from these same attributes at trigger ON)."""
        focal_length = video.width * 0.5 / np.tan(self.fov * 0.5)
        recorded = session.get('camera.fx')
        try:
            recorded = float(recorded) if recorded is not None else None
        except ValueError:
            recorded = None
        if recorded is not None and not recorded > 0:
            recorded = None
        self._replay_intrinsics_source = 'camera.fov_deg'
        if (source == 'session' and recorded is not None and
                abs(recorded - focal_length) > 0.01 * focal_length):
            self.get_logger().warn(
                f'the recording says its camera has fx={recorded:.2f} px (session.json), not the '
                f'{focal_length:.2f} px that camera.fov_deg={np.degrees(self.fov):.2f} gives for a '
                f'{video.width} px wide image; the replay goes with the recording')
            focal_length, self._replay_intrinsics_source = recorded, 'session.json'
        centre = (video.width / 2.0, video.height / 2.0)
        for name, wanted in (('camera.cx', centre[0]), ('camera.cy', centre[1])):
            value = session.get(name)
            if value is not None and abs(float(value) - wanted) > 0.5:
                self.get_logger().warn(
                    f'the recording puts the principal point at {name}={value}, the tracker '
                    'assumes the image centre; the line of sight is off by that much')
        if (self.cam_width_px, self.cam_height_px) != (video.width, video.height):
            self.get_logger().warn(
                f'camera.width_px/camera.height_px are {self.cam_width_px}x{self.cam_height_px}; '
                f'the replay uses the video size {video.width}x{video.height}')
        self.cam_width_px, self.cam_height_px = video.width, video.height
        self.cam_focal_length = focal_length
        self.los_estimator = TargetLosEstimator(
            self.cam_focal_length, centre, rate_tau=self.los_estimator.rate_tau)

    def _warn_if_not_like_the_board(self, session):
        """The boxes the on-board tracker published are the obvious reference for a replay. That
        is only a comparison of the two pipelines when both ran the same way."""
        self._replay_board = board_tracker_settings(session)
        if not self._replay_board:
            return
        current = {name: self.get_parameter(name).value for name in self._replay_declared}
        differences = differing_settings(self._replay_board, current)
        detector = os.path.basename(self._replay_board.get('yolo_engine', ''))
        text = ', '.join(f'{name}={board} (replay {mine})' for name, board, mine in differences)
        self.get_logger().warn(
            'the on-board tracker of this recording ran ' +
            (text + '; ' if text else 'the compared settings the same way; ') +
            f'detector {detector or "unknown"}' +
            ('' if not differences else '. Its boxes in the bag are not a like-for-like reference'))

    def _write_trace_header(self, session, triggers):
        if self._replay_trace is None:
            return
        engines = {}
        for name in ('trt_engine_path', 'nanotrack_backbone', 'nanotrack_head'):
            path = self.get_parameter(name).get_parameter_value().string_value
            engines[name] = {'path': path, 'size': os.path.getsize(path) if os.path.isfile(path) else None}
        schedule = self._replay_schedule
        bag = self.get_parameter('replay.bag').get_parameter_value().string_value
        self._replay_trace.write({
            'type': 'header',
            'video': self._replay_video.path,
            'bag': bag or None,
            'width': self.cam_width_px, 'height': self.cam_height_px,
            'focal_length_px': self.cam_focal_length,
            'fov_deg': float(np.degrees(self.fov)),
            'intrinsics_source': self._replay_intrinsics_source,
            'session_found': self._replay_session_found,
            'pose_pairing': self._replay_pose_pairing,
            'frames': self._replay_video.frame_count, 'video_duration_s': self._replay_video.duration,
            'stride': self._replay_frame_stride, 'rate': self._replay_rate,
            'schedule': {
                'on_time': schedule.on_time, 'start_time': schedule.start_time,
                'end_time': schedule.end_time, 'off_time': schedule.off_time,
                'off_source': schedule.off_source, 'lead': schedule.lead},
            'triggers': [{'t': stamp, 'kind': kind} for stamp, kind in triggers],
            'gimbal_samples': len(self._replay_poses),
            'on_board_tracker': self._replay_board,
            'on_board_source_revision': bag_source_revision(bag) if bag else None,
            'engines': engines,
            'parameters': {name: self.get_parameter(name).value
                           for name in sorted(self._replay_declared)},
        })

    # ---- image source ----------------------------------------------------------------------------------
    def start_preview(self):
        """Replay never polls the simulator (anything subscribing to /airsim/image_raw would
        otherwise make the base loop open an AirSim client). The base loop is started with its
        stop flag set, so it only runs its tail: the timing bookkeeping the frame loop needs."""
        self.preview_stop = threading.Event()
        self.preview_stop.set()
        self.preview_thread = threading.Thread(target=self.preview_loop, daemon=True)
        self.preview_thread.start()

    def _next_frame(self):
        """Wait for the next frame of the recording to be due, and keep it for the frame loop.

        The waiting is done here and not inside read_image_from_airsim(), so that the base
        class's frame-to-frame timing and the processing time measured per frame contain no
        waiting for the recording's pace.
        """
        started = time.perf_counter()
        self._replay_pending = self._replay_source.next_frame()
        self._replay_frame_wait = time.perf_counter() - started

    def read_image_from_airsim(self, source, image_request=None):
        """The frame _next_frame() kept, with its capture-time camera rotation.

        Same contract as the base method: (3-channel image, capture time) and
        self.frame_camera_rotation set for that frame. Without any gimbal sample the rotation is
        the identity and the pose is flagged unknown, so that no line of sight is published for
        it (the Kalman filter still runs, uncompensated).
        """
        started = time.perf_counter()
        self._replay_frame_pose_valid = False
        self._replay_published = False
        result, self._replay_pending = self._replay_pending, None
        if result is None:
            return None, 0.0
        frame, frame_ts, index = result
        image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        rotation, gap = self._replay_poses.pose_at(frame_ts, self._replay_pose_pairing)
        self._replay_frame_pose_valid = rotation is not None and gap <= self._replay_poses.max_gap
        self.frame_camera_rotation = np.eye(3) if rotation is None else rotation
        self._replay_frame_index = index
        self._replay_frame_stamp_ns = self._replay_frame_times_us[index] * 1000
        self._replay_frame_index_by_id[self.frame_id_counter + 1] = index
        self._replay_frame_read = time.perf_counter() - started
        self._last_rpc_seconds = self._replay_frame_read
        return image, frame_ts

    def publish_detections(self, box, timestamp=None, camera_rotation=None, reanchored=False):
        self._replay_published = True
        self._replay_last_published = tuple(box) if box is not None else None
        self._replay_last_reanchored = bool(reanchored)
        if camera_rotation is not None and not self._replay_frame_pose_valid:
            camera_rotation = None          # no line of sight without a camera pose
        if timestamp is not None:
            if not self.PUBLISH_PREDICTION:
                # the box belongs to a frame: its capture time, exact to the microsecond
                timestamp = Time(nanoseconds=self._replay_frame_stamp_ns).to_msg()
        elif self._replay_clock is not None:
            # the "no target" of trigger OFF, on the recorded time axis like everything else
            now_ns = int(self._replay_clock.now() * 1e9)
            timestamp = Time(nanoseconds=max(self.last_detection_stamp_ns + 1000, now_ns)).to_msg()
        if camera_rotation is None and box is not None:
            return self._publish_without_pose(box, timestamp, reanchored)
        return super().publish_detections(box, timestamp, camera_rotation, reanchored)

    def _publish_without_pose(self, box, timestamp, reanchored):
        """The base class reports a box without a camera rotation as an error, on every frame.
        A replay without a bag has no pose for any frame and says so once (at start); for this
        one call the node's logger is one that keeps quiet about exactly that."""
        self._replay_quiet_los = True
        try:
            return super().publish_detections(box, timestamp, None, reanchored)
        finally:
            self._replay_quiet_los = False

    def get_logger(self):
        """The node's logger - except while the frame loop publishes a box without a camera
        pose: then one that keeps quiet about that (see _publish_without_pose)."""
        logger = super().get_logger()
        if not getattr(self, '_replay_quiet_los', False):
            return logger
        if self._replay_quiet_logger is None or self._replay_quiet_logger.logger is not logger:
            self._replay_quiet_logger = QuietAboutThat(logger)
        return self._replay_quiet_logger

    def process(self):
        """The frame loop, started by trigger ON like the base one (which needs AirSim)."""
        made_context = False
        reader = None
        exit_event = base_module.shared_data['exit_event']
        try:
            cuda.init()
            self.cuda_device = cuda.Device(0)
            self.cuda_ctx = self.cuda_device.make_context()
            made_context = True
            if self._replay_schedule.lead > 0:
                self._warm_up_tracker()
            if exit_event.is_set():
                return
            # The decoder is sought to the window's first frame: a replay that starts in the
            # middle of a long recording must not decode its way there while frames are due.
            first, _ = PacedFrames.bounds(self._replay_times, self._replay_schedule.start_time,
                                          self._replay_schedule.end_time)
            reader = VideoReader(self._replay_video, start_index=first)
            self._replay_source = PacedFrames(
                reader, self._replay_frame_times_us, self._replay_clock,
                start_time=self._replay_schedule.start_time, end_time=self._replay_schedule.end_time,
                stop_event=exit_event, stride=self._replay_frame_stride)
            self._replay_source.prime()
            if first > 0:
                self.get_logger().info(
                    f'decoder sought to frame {first} of the recording '
                    f'({self._replay_source.window[0] - self._replay_times[0]:.3f} s in)')
            late_by = self._replay_clock.now() - self._replay_schedule.start_time
            if late_by > 0:
                # lead 0 (engines load while frames are due) or a warm-up that overran the lead
                self.get_logger().warn(
                    f'{self._replay_source.count_due(self._replay_clock.now())} frames were already '
                    f'due when the frame loop started ({late_by * 1e3:.0f} ms after the first frame '
                    'of the window) and are skipped: neither the simulator node nor the on-board '
                    'tracker loses frames that way')
            self.get_logger().info(
                f'replaying {self._replay_source.delivery_count} frames from '
                f'{self._replay_source.window[0]:.6f}')
            detector_thread = self.trt_thread
            while not exit_event.is_set():
                self._next_frame()
                if self._replay_pending is None:
                    break
                started = time.perf_counter()
                processed = self.process_frame_callback(self._replay_source, None)
                self._trace_frame(processed, started)
                self._trace_yolo_events()
                if self.trt_thread is not detector_thread:
                    # The base loop replaces a detector thread that died and carries on without
                    # detections; a replay that keeps losing its detector is no tracker result.
                    detector_thread = self.trt_thread
                    self._replay_detector_deaths += 1
                    if self._replay_detector_deaths >= MAX_DETECTOR_DEATHS:
                        raise ReplayError(
                            f'the detector thread died {self._replay_detector_deaths} times (see '
                            'the errors above); the replay is stopped rather than run without '
                            'detections')
        except Exception:
            self._replay_work_error = traceback.format_exc()
            self.get_logger().error('replay frame loop failed:\n' + self._replay_work_error)
            self._replay_work_failed.set()
            exit_event.set()
        finally:
            # Free the engines while this thread's CUDA context is still current.
            self.tracker = None
            if reader is not None:
                reader.close()
            if made_context:
                self.cuda_ctx.pop()

    def _warm_up_tracker(self):
        """Load the tracker engines and run them once while no frame is due yet: switched on in
        flight the node has long been running when the target appears."""
        started = time.perf_counter()
        tracker = TrackerWrapper(
            nanotrack_backbone=self.NANOTRACK_BACKBONE, nanotrack_head=self.NANOTRACK_HEAD,
            enable_dcf=self.ENABLE_DCF, dcf_fixed_template=self.DCF_FIXED_TEMPLATE,
            dcf_learning_rate=self.DCF_LEARNING_RATE, dcf_lambda=self.DCF_LAMBDA,
            dcf_psr_thresh=self.DCF_PSR_THRESH)
        texture = np.random.default_rng(0).integers(0, 256, (240, 320, 3)).astype(np.uint8)
        if not tracker.initialize(texture, (140, 100, 40, 40)) or not tracker.update(texture)[0]:
            # left alone, the base class would try again on every detection and never say why
            raise ReplayError('the tracker engines did not run on a warm-up frame (see the errors '
                              'above): wrong or mismatched NanoTrack engine files?')
        # initialize_tracker_from_box() keeps a NanoTrack tracker it finds, and re-initialises it
        self.tracker = tracker
        # The first frame the base class tracks is also the first on which it draws its box, and
        # OpenCV's first rectangle() from a (x, y, w, h) tuple costs 130 ms and more, once per
        # process: every frame due meanwhile is lost. Paid here, while no frame is due.
        canvas = np.zeros((60, 80, 3), np.uint8)
        cv2.rectangle(canvas, (10, 10, 8, 8), (0, 255, 0), 2, 1)
        cv2.putText(canvas, 'warm-up', (1, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        self._replay_warmup_ms = (time.perf_counter() - started) * 1e3
        self.get_logger().info(
            f'tracker engines loaded and warmed up in {self._replay_warmup_ms:.0f} ms')

    # ---- trace -----------------------------------------------------------------------------------------
    def _trace_frame(self, processed, started):
        if not processed:
            return
        self._replay_proc_ms.append((time.perf_counter() - started) * 1e3)
        if self._replay_trace is None:
            return
        display_box = self.display_box
        published = self._replay_last_published if self._replay_published else None
        self._replay_trace.write({
            'type': 'frame', 't': self._replay_frame_stamp_ns * 1e-9, 'frame': self._replay_frame_index,
            'state': getattr(self, 'last_status_text_index', -1),
            'tracking': bool(self.tracker_initialized),
            'tracker_box': list(display_box) if display_box else None,
            'bbox': list(published) if published else None,
            'published': self._replay_published,
            'reanchored': self._replay_last_reanchored,
            'pose': self._replay_frame_pose_valid,
            'yolo_lost': int(self.yolo_lost), 'jump_counter': int(getattr(self, 'jump_counter', 0)),
            'wait_ms': self._replay_frame_wait * 1e3, 'read_ms': self._replay_frame_read * 1e3,
            'proc_ms': self._replay_proc_ms[-1]})

    def _trace_yolo_events(self):
        spy = base_module.shared_data
        if not isinstance(spy, YoloEventSpy):
            return
        while spy.events:
            event = spy.events.popleft()
            self._replay_yolo_jobs += 1
            self._replay_yolo_hits += bool(event['detections'])
            if self._replay_trace is not None:
                self._replay_trace.write({
                    'type': 'yolo', 'frame': self._replay_frame_index_by_id.get(event['frame_id']),
                    'detections': event['detections'], 'roi': event['roi'],
                    'latency_ms': (event['done'] - event['requested']) * 1e3,
                    'served_frame': self._replay_frame_index,
                    'completed': event.get('completed', True)})

    def _trace_footer(self, error):
        source = self._replay_source
        self._trace_yolo_events()
        summary = {
            'type': 'summary', 'error': error,
            'frames': source.frame_count if source else 0,
            'deliverable': source.delivery_count if source else 0,
            'processed': len(self._replay_proc_ms),
            'skipped': source.skipped if source else 0,
            # what OFF cut off: frames of the window that were never due
            # frames that were due to be delivered but never were (OFF came first)
            'undelivered': (source.delivery_count - source.returned - source.skipped
                            if source else 0),
            'detector_deaths': self._replay_detector_deaths,
            'yolo_jobs': self._replay_yolo_jobs, 'yolo_detections': self._replay_yolo_hits,
            'warmup_ms': self._replay_warmup_ms,
            'proc_ms': _stats(self._replay_proc_ms), 'records': 0}
        if self._replay_trace is not None:
            summary['records'] = self._replay_trace.records + 1
            self._replay_trace.write(summary)
        return summary

    # ---- schedule --------------------------------------------------------------------------------------
    def _drive(self):
        """Switches the tracker on, waits, switches it off: the operator's part of a flight."""
        error = None
        summary = None
        try:
            schedule = self._replay_schedule
            clock = ReplayClock(schedule.on_time, self._replay_rate)
            self._replay_clock = clock
            self._issue_trigger('ON', schedule.on_time)
            if not (self.running and self.work_thread.is_alive()):
                raise ReplayError('the tracker did not start on trigger ON')
            while not self._replay_stop.is_set() and not self._replay_work_failed.is_set():
                remaining = clock.seconds_until(schedule.off_time)
                if remaining <= 0:
                    break
                self._replay_stop.wait(min(remaining, 0.05))
            if self._replay_stop.is_set() or not rclpy.ok():
                return
            self._issue_trigger('OFF', clock.now())
        except Exception:
            error = traceback.format_exc()
            self.get_logger().error('replay schedule failed:\n' + error)
            if self.running and not self._replay_stop.is_set() and rclpy.ok():
                try:
                    self._issue_trigger('OFF', self._replay_clock.now())
                except Exception:
                    self.get_logger().error('tracker OFF failed:\n' + traceback.format_exc())
        finally:
            if error is None and self._replay_work_failed.is_set():
                error = self._replay_work_error
            self._replay_failed = error is not None
            try:
                # Taken down by request (Ctrl-C, shutdown): no summary over a frame loop that
                # may still be running.
                if not self._replay_stop.is_set() and rclpy.ok():
                    summary = self._trace_footer(error)
                    stats = summary['proc_ms']
                    self.get_logger().info(
                        f"replay {'failed' if error else 'finished'}: {summary['processed']} of "
                        f"{summary['deliverable']} frames processed, {summary['skipped']} skipped"
                        + (f", {summary['undelivered']} not reached" if summary['undelivered'] else '')
                        + f", proc ms mean {stats['mean']:.1f} / p95 {stats['p95']:.1f} / "
                          f"max {stats['max']:.1f}")
            except Exception:
                # a trace that cannot be written must not keep the node from ending
                self._replay_failed = True
                self.get_logger().error('could not write the trace summary:\n' + traceback.format_exc())
            finally:
                if self._replay_exit_on_finish or self._replay_failed:
                    self.replay_finished.set()

    def _issue_trigger(self, kind, stamp):
        message = Header()
        message.stamp = Time(seconds=stamp).to_msg()
        message.frame_id = kind
        self.tracker_trigger_callback(message)

    # ---- shutdown --------------------------------------------------------------------------------------
    def destroy_node(self):
        """Main thread only. The scheduler goes first: it must not switch the tracker on or off
        on a node that is being taken down."""
        self._replay_stop.set()
        driver = getattr(self, '_replay_driver', None)
        if driver is not None and driver is not threading.current_thread() and driver.is_alive():
            driver.join(timeout=10.0)
        super().destroy_node()
        if getattr(self, '_replay_trace', None) is not None:
            self._replay_trace.close()


def _stats(values):
    """mean / p95 / max of a list of milliseconds (zeros when it is empty)."""
    if not values:
        return {'mean': 0.0, 'p95': 0.0, 'max': 0.0}
    ordered = sorted(values)
    return {'mean': sum(ordered) / len(ordered),
            'p95': ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            'max': ordered[-1]}


def main(args=None):
    rclpy.init(args=args)
    try:
        node = ReplayTrackerNode()
    except (Exception, KeyboardInterrupt) as error:  # the node could not even be built: say why
        print(f'replay cannot start: {error}', file=sys.stderr)
        rclpy.try_shutdown()
        return 2
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.replay_finished.is_set():
                break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        failed = node._replay_failed
        rclpy.try_shutdown()
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
