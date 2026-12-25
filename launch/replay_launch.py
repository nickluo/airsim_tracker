#!/usr/bin/env python3
"""Replay a drone_tracker recording (MJPEG video + ROS 2 bag) through the tracker.

    ros2 launch airsim_tracker replay_launch.py video:=<recording.mov> bag:=<bag directory>

The frames come from the recording at the pace they were captured, the camera rotation at each
frame's capture time from the bag's /fpv/gimbal, and the ON/OFF schedule from the bag's
/fpv/tracker_trigger. The tracker runs with the operating point of launch.py (see
tracker_parameters below); the camera is the real one by default (71.51 deg horizontal field of
view; the image size comes from the video, and the focal length the recording's session.json
names wins over the field of view).

What a run leaves in `output_dir`: trace.jsonl (every processed frame with its boxes, state and
timings, the detector jobs, the node's parameters and what the on-board tracker ran with) and,
with record_bag, a bag of /fpv/target_bbox, /fpv/target_los and /fpv/tracker_state.

Everything runs on its own ROS domain (domain_id, discovery limited to localhost): the replayed
boxes and triggers never reach the simulator or a vehicle, and nothing of theirs reaches it. To
look at the topics from another terminal, export ROS_DOMAIN_ID and ROS_AUTOMATIC_DISCOVERY_RANGE
there the way this launch does. Paths are used as given: nothing expands `~`.
"""
import os
from datetime import datetime

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction,
    RegisterEventHandler, SetEnvironmentVariable, UnsetEnvironmentVariable)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, TextSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _setting(name, kind):
    """A launch argument as a parameter of a known type. Left to launch_ros, a text value is
    read by YAML's rules: '1e-3' stays a string, '20261223' becomes an int, a path with ' #' in
    it is cut short, and the node dies on the type mismatch."""
    return ParameterValue(LaunchConfiguration(name), value_type=kind)


def tracker_parameters():
    """The tracker's operating point: the values launch.py runs with in the simulator.

    test_replay_launch.py checks the constants and argument defaults against launch.py, so the
    two cannot drift apart. What is deliberately different: the camera is the recorded one (its
    field of view is an argument, the image size comes from the video), there is no capture pacing
    (the frames arrive at the pace they were captured); show_video and profile are on here
    (launch.py: off), and the annotated image goes into the recorded bag only when record_images
    is on as well.
    """
    return {
        'trt_engine_path': _setting('trt_engine_path', str),
        'nanotrack_backbone': _setting('nanotrack_backbone', str),
        'nanotrack_head': _setting('nanotrack_head', str),
        'target_class_id': 0,                # the node declares an integer
        'yolo_conf_threshold': _setting('yolo_conf_threshold', float),
        'yolo_nms_threshold': _setting('yolo_nms_threshold', float),
        'yolo_interval': _setting('yolo_interval', int),
        'iou_reset_threshold': _setting('iou_reset_threshold', float),
        'iou_calibrate_threshold': _setting('iou_calibrate_threshold', float),
        'lost_max_count': _setting('lost_max_count', int),
        'max_position_jump': _setting('max_position_jump', float),
        'position_jump_size_ratio': _setting('position_jump_size_ratio', float),
        'tracker_type': 'nanotrack',
        'enable_dcf': _setting('enable_dcf', bool),
        'dcf_fixed_template': _setting('dcf_fixed_template', bool),
        'dcf_lambda': _setting('dcf_lambda', float),
        'show_video': _setting('show_video', bool),
        'profile': _setting('profile', bool),
        'publish_prediction': False,
        'camera.fov_deg': _setting('camera_fov_deg', float),
    }


def replay_parameters():
    return {
        'replay.video': _setting('video', str),
        'replay.bag': _setting('bag', str),
        'replay.rate': _setting('rate', float),
        'replay.frame_stride': _setting('frame_stride', int),
        'replay.start_offset': _setting('start_offset', float),
        'replay.duration': _setting('duration', float),
        'replay.lead': _setting('lead', float),
        'replay.exit_on_finish': _setting('exit_on_finish', bool),
        'replay.intrinsics': _setting('intrinsics', str),
        'replay.pose_pairing': _setting('pose_pairing', str),
        'replay.video_start_time': _setting('video_start_time', float),
        'replay.trace': _setting('trace', str),
    }


#: name, default (None = required), description
ARGUMENTS = [
    ('video', None, 'Recording in MVVideo format (MJPEG in .mov, start time in the artist tag).'),
    ('bag', '', 'ROS 2 bag recorded with the video: /fpv/gimbal and /fpv/tracker_trigger.'),
    ('rate', '1.0', 'Playback rate; below 1 is slow motion (more time per frame).'),
    ('frame_stride', '1', 'Deliver every n-th frame; 2 replays a 60 fps recording at 30 fps.'),
    ('start_offset', '0.0', 'Seconds of video to skip.'),
    ('duration', '0.0', 'Seconds to replay; 0 replays to the end.'),
    ('lead', '2.0', 'Tracker ON this long before the first frame (engines load meanwhile).'),
    ('intrinsics', 'session',
     "'session': the focal length the recording's session.json names wins over camera_fov_deg; "
     "'fov': always the one from camera_fov_deg."),
    ('pose_pairing', 'slerp',
     "Camera rotation at a frame's capture time: 'slerp' interpolates between the bag's /fpv/gimbal "
     "samples, 'nearest' takes the nearest sample as the on-board tracker does."),
    ('video_start_time', '0.0',
     'Capture time of the first frame (seconds, unix time) for a video whose container carries '
     'none; 0 takes the time from the container.'),
    ('camera_fov_deg', '71.51',
     'Horizontal field of view of the recorded camera: 71.51 for the 4 mm lens, 51.28 for 6 mm.'),
    ('trt_engine_path', os.path.join('models', 'balloon_modelopt_int8.engine'),
     'Path to the TensorRT engine file.'),
    ('nanotrack_backbone', os.path.join('models', 'nanotrack_backbone_fp16.engine'),
     'Path to the NanoTrack backbone engine file.'),
    ('nanotrack_head', os.path.join('models', 'nanotrack_head_fp16.engine'),
     'Path to the NanoTrack head engine file.'),
    ('yolo_conf_threshold', '0.4', 'Confidence threshold for YOLO detection.'),
    ('yolo_nms_threshold', '0.4', 'NMS threshold for YOLO detection.'),
    ('yolo_interval', '4', 'Run YOLO every this many frames.'),
    ('iou_reset_threshold', '0.4', 'Re-initialise the tracker below this IoU with YOLO.'),
    ('iou_calibrate_threshold', '0.8', 'Above this IoU a YOLO box only confirms the track.'),
    ('lost_max_count', '5', 'YOLO runs without a detection before the target is lost.'),
    ('max_position_jump', '150.0',
     'Box centre jump (pixels) taken as a jump to another object.'),
    ('position_jump_size_ratio', '1.0',
     'The jump threshold is raised to this many target sizes; 0 is the plain pixel threshold '
     '(what the on-board tracker does).'),
    ('enable_dcf', 'True', 'Fuse a grayscale DCF for a stable box centre.'),
    ('dcf_fixed_template', 'True', 'DCF learns its template only at init / re-anchor.'),
    ('dcf_lambda', '0.0001', 'DCF regularisation.'),
    ('show_video', 'True',
     'Publish the annotated /airsim/image_raw (6.9 MB a frame at 1920x1200).'),
    ('profile', 'True', 'Print the [prof] timing line every 60 frames.'),
    ('output_dir', '', 'Where the trace and the recorded bag go (default: under ~/.ros).'),
    ('record_bag', 'True', 'Record the published topics with ros2 bag record.'),
    ('record_images', 'False',
     'Also record the annotated /airsim/image_raw into the bag (6.9 MB a frame at 1920x1200; '
     'needs show_video).'),
    ('exit_on_finish', 'True', 'Shut the launch down when the replay is over.'),
    ('domain_id', '97', 'Private ROS domain of the replay (0..232).'),
]
ARGUMENT_NAMES = frozenset(name for name, _, _ in ARGUMENTS) | {'trace'}
OUTPUT_TOPICS = ['/fpv/target_bbox', '/fpv/target_los', '/fpv/tracker_state']


def _truthy(text):
    return text.strip().lower() in ('1', 'true', 'yes', 'on')


def _check_launch(context):
    """A launch argument that was never declared is stored without a word: `rat:=2.0` would
    replay at rate 1.0 as if nothing was wrong."""
    unknown = sorted(set(context.launch_configurations) - ARGUMENT_NAMES)
    if unknown:
        raise RuntimeError(
            f'unknown launch argument(s) {", ".join(unknown)}; '
            f'the arguments are {", ".join(sorted(ARGUMENT_NAMES))}')
    domain = LaunchConfiguration('domain_id').perform(context)
    if not domain.isdigit() or not 0 <= int(domain) <= 232:
        raise RuntimeError(f'domain_id must be a number from 0 to 232, not {domain!r}')
    return []


def _record_outputs(context):
    """Make sure the output directory exists (the trace goes there too) and start ros2 bag
    record on the published topics (nothing to record when record_bag is false)."""
    output_dir = LaunchConfiguration('output_dir').perform(context)
    os.makedirs(output_dir, exist_ok=True)
    if not _truthy(LaunchConfiguration('record_bag').perform(context)):
        return []
    # ros2 bag record refuses an existing directory: never reuse one
    bag = os.path.join(output_dir, 'bag')
    suffix = 0
    while os.path.exists(bag):
        suffix += 1
        bag = os.path.join(output_dir, f'bag_{suffix}')
    topics = list(OUTPUT_TOPICS)
    if all(_truthy(LaunchConfiguration(name).perform(context)) for name in ('show_video', 'record_images')):
        topics.append('/airsim/image_raw')
    recorder = ExecuteProcess(
        name='replay_record',
        cmd=['ros2', 'bag', 'record', '--storage', 'sqlite3', '--output', bag,
             '--disable-keyboard-controls', '--topics', *topics],
        output='log')
    return [recorder, RegisterEventHandler(OnProcessExit(
        target_action=recorder, on_exit=_exited('replay recorder')))]


def _exited(what):
    """Log a process's exit code (ros2 launch's own exit status cannot carry it) and end the
    launch: a replay without its recorder, or a recorder without its replay, is worth nothing."""
    def handle(event, context):
        code = event.returncode
        return [LogInfo(msg=TextSubstitution(text=f'{what} exited with code {code}')),
                EmitEvent(event=Shutdown(reason=TextSubstitution(text=f'{what} exited ({code})')))]
    return handle


def generate_launch_description():
    share = get_package_share_directory('airsim_tracker')
    declared = []
    for name, default, description in ARGUMENTS:
        if name == 'output_dir' and not default:
            default = os.path.join(
                os.path.expanduser('~/.ros/airsim_tracker_replay'),
                datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        elif name in ('trt_engine_path', 'nanotrack_backbone', 'nanotrack_head'):
            default = os.path.join(share, default)
        declared.append(DeclareLaunchArgument(
            name, **({} if default is None else {'default_value': default}),
            description=description))
    # The trace goes next to the bag unless a file is named.
    declared.append(DeclareLaunchArgument(
        'trace', default_value=[LaunchConfiguration('output_dir'), '/trace.jsonl'],
        description='Trace file (JSONL).'))

    replay_node = Node(
        package='airsim_tracker',
        executable='airsim_replay_tracker_node',
        name='airsim_replay_tracker',
        output='screen',
        emulate_tty=True,
        parameters=[tracker_parameters(), replay_parameters()])

    return LaunchDescription(
        declared + [
            # The replay talks only to itself: its own domain, discovery on localhost only.
            # ROS_LOCALHOST_ONLY is unset because the shell may export it and the two settings
            # are not meant to be combined.
            SetEnvironmentVariable('ROS_DOMAIN_ID', LaunchConfiguration('domain_id')),
            SetEnvironmentVariable('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST'),
            UnsetEnvironmentVariable('ROS_LOCALHOST_ONLY'),
            OpaqueFunction(function=_check_launch),
            LogInfo(msg=[
                'Replay output: ', LaunchConfiguration('output_dir'),
                '  (ROS domain ', LaunchConfiguration('domain_id'), ', localhost only)']),
            # registered before the processes, so a process that dies at once is not left behind
            RegisterEventHandler(OnProcessExit(
                target_action=replay_node, on_exit=_exited('replay node'))),
            OpaqueFunction(function=_record_outputs),
            replay_node,
        ])
