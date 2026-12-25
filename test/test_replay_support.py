"""replay_support: camera pose timeline, ON/OFF schedule, detector job log, trace, bag loading."""
import json
import math
import threading

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from airsim_tracker.replay_support import (
    PoseTimeline, ReplayError, TraceWriter, YoloEventSpy, board_tracker_settings,
    bag_source_revision, differing_settings, load_replay_bag, names_not_declared, plan_replay,
    recording_session, slerp)


# ---- PoseTimeline --------------------------------------------------------------------------------------
def yaw_about_z(degrees):
    return Rotation.from_euler('z', degrees, degrees=True).as_quat()


def yaw_of(matrix):
    return np.degrees(Rotation.from_matrix(matrix).as_euler('zyx')[0])


def test_pose_is_interpolated_between_neighbouring_samples():
    timeline = PoseTimeline([(0.0, yaw_about_z(0)), (1.0, yaw_about_z(90))], max_gap=2.0)
    for stamp, yaw in ((0.25, 22.5), (0.75, 67.5), (0.0, 0.0), (1.0, 90.0)):
        rotation, gap = timeline.pose_at(stamp)
        assert yaw_of(rotation) == pytest.approx(yaw) and gap == 0.0


def test_across_a_gap_the_nearest_sample_is_taken_and_its_distance_reported():
    timeline = PoseTimeline([(0.0, yaw_about_z(0)), (1.0, yaw_about_z(90))], max_gap=0.2)
    rotation, gap = timeline.pose_at(0.1)
    assert yaw_of(rotation) == pytest.approx(0.0) and gap == pytest.approx(0.1)   # nearest, not interpolated
    rotation, gap = timeline.pose_at(0.9)
    assert yaw_of(rotation) == pytest.approx(90.0) and gap == pytest.approx(0.1)
    rotation, gap = timeline.pose_at(0.5)                # far from both: still a rotation ...
    assert yaw_of(rotation) == pytest.approx(0.0) and gap == pytest.approx(0.5)   # ... and a gap to judge it by


def test_neighbours_exactly_max_gap_apart_are_still_interpolated():
    timeline = PoseTimeline([(0.0, yaw_about_z(0)), (2.0, yaw_about_z(90))], max_gap=2.0)
    rotation, gap = timeline.pose_at(1.0)
    assert yaw_of(rotation) == pytest.approx(45.0) and gap == 0.0


def test_with_the_on_board_pairing_the_nearest_sample_is_taken_even_between_close_ones():
    timeline = PoseTimeline([(0.0, yaw_about_z(0)), (1.0, yaw_about_z(90))], max_gap=2.0)
    assert yaw_of(timeline.pose_at(0.25, 'nearest')[0]) == pytest.approx(0.0)
    assert yaw_of(timeline.pose_at(0.75, 'nearest')[0]) == pytest.approx(90.0)


def test_a_single_sample_is_used_however_far_with_its_distance():
    timeline = PoseTimeline([(10.0, yaw_about_z(30))], max_gap=0.2)
    rotation, gap = timeline.pose_at(10.15)
    assert yaw_of(rotation) == pytest.approx(30.0) and gap == pytest.approx(0.15)
    rotation, gap = timeline.pose_at(10.25)
    assert yaw_of(rotation) == pytest.approx(30.0) and gap == pytest.approx(0.25)


def test_without_samples_or_for_an_odd_time_there_is_no_pose():
    for timeline, stamp in ((PoseTimeline(), 1.0), (PoseTimeline([(0.0, yaw_about_z(0))]), float('nan'))):
        rotation, gap = timeline.pose_at(stamp)
        assert rotation is None and gap == math.inf


def test_invalid_samples_are_dropped_and_counted():
    timeline = PoseTimeline([
        (0.0, (0.0, 0.0, 0.0, 0.0)),            # zero quaternion
        (1.0, (float('nan'), 0.0, 0.0, 1.0)),   # not finite
        (2.0, (1.0, 0.0, 0.0)),                 # wrong shape
        (float('inf'), yaw_about_z(10)),        # odd stamp
        (3.0, yaw_about_z(45)),
    ])
    assert timeline.rejected == 4 and len(timeline) == 1
    rotation, _ = timeline.pose_at(3.0)
    assert yaw_of(rotation) == pytest.approx(45.0)


def test_samples_may_come_unsorted_unnormalised_and_twice():
    timeline = PoseTimeline([
        (1.0, yaw_about_z(90)), (0.0, 2.0 * yaw_about_z(0)), (1.0, yaw_about_z(180))], max_gap=2.0)
    assert len(timeline) == 2                       # the later sample of a repeated stamp wins
    assert yaw_of(timeline.pose_at(1.0)[0]) == pytest.approx(180.0)
    assert yaw_of(timeline.pose_at(0.5)[0]) == pytest.approx(90.0)


@pytest.mark.parametrize('max_gap', [0.0, -1.0, float('nan')])
def test_pose_max_gap_must_be_positive(max_gap):
    with pytest.raises(ValueError):
        PoseTimeline(max_gap=max_gap)


def test_slerp_takes_the_short_arc_and_copes_with_nearly_identical_quaternions():
    halfway = slerp(yaw_about_z(0), yaw_about_z(90), 0.5)
    assert np.degrees(Rotation.from_quat(halfway).as_euler('zyx')[0]) == pytest.approx(45.0)
    same = slerp(yaw_about_z(10), -yaw_about_z(10), 0.3)        # q and -q are the same rotation
    assert np.degrees(Rotation.from_quat(same).as_euler('zyx')[0]) == pytest.approx(10.0)
    assert np.linalg.norm(slerp(yaw_about_z(0), yaw_about_z(1), 0.5)) == pytest.approx(1.0)


# ---- plan_replay ---------------------------------------------------------------------------------------
TIMES = [100.0 + 0.5 * index for index in range(10)]          # 100.0 .. 104.5


def test_default_schedule_warms_up_two_seconds_and_switches_off_half_a_second_after():
    schedule = plan_replay(TIMES)
    assert (schedule.start_time, schedule.end_time) == (100.0, 104.5)
    assert (schedule.on_time, schedule.off_time) == (98.0, 105.0)
    assert (schedule.off_source, schedule.lead) == ('tail', 2.0)


def test_the_bag_off_trigger_is_used_when_it_follows_the_last_frame_closely():
    inside = plan_replay(TIMES, off_trigger=104.8)
    assert (inside.off_time, inside.off_source) == (104.8, 'bag')
    assert plan_replay(TIMES, off_trigger=105.0).off_source == 'bag'        # exactly the tail
    later = plan_replay(TIMES, off_trigger=105.1)
    assert (later.off_time, later.off_source) == (105.0, 'tail')


@pytest.mark.parametrize('off_trigger', [97.0, 98.0])          # before ON, and at ON
def test_an_off_trigger_at_or_before_on_is_ignored(off_trigger):
    assert plan_replay(TIMES, off_trigger=off_trigger).off_source == 'tail'


def test_an_off_trigger_before_the_windows_first_frame_is_not_used():
    """The bag's OFF from before the stretch that is replayed would switch the tracker off
    before there is anything to show it."""
    schedule = plan_replay(TIMES, lead=2.0, start_offset=3.0, off_trigger=102.5)
    assert (schedule.start_time, schedule.off_time, schedule.off_source) == (103.0, 105.0, 'tail')


def test_an_off_trigger_right_at_the_windows_first_frame_is_used():
    schedule = plan_replay(TIMES, lead=2.0, start_offset=3.0, off_trigger=103.0)
    assert (schedule.off_time, schedule.off_source) == (103.0, 'bag')


def test_duration_and_start_offset_cut_the_window():
    schedule = plan_replay(TIMES, start_offset=1.0, duration=2.0)
    assert (schedule.start_time, schedule.end_time) == (101.0, 103.0)
    assert (schedule.on_time, schedule.off_time) == (99.0, 103.5)


def test_no_lead_switches_on_at_the_first_frame():
    assert plan_replay(TIMES, lead=0.0).on_time == 100.0


@pytest.mark.parametrize('kwargs, message', [
    ({'start_offset': 10.0}, 'past the last frame'),
    ({'lead': -0.1}, 'lead'), ({'start_offset': -1.0}, 'start_offset'),
    ({'duration': -1.0}, 'duration'), ({'duration': float('inf')}, 'duration'),
])
def test_impossible_windows_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        plan_replay(TIMES, **kwargs)


def test_a_video_without_frames_cannot_be_scheduled():
    with pytest.raises(ValueError, match='no frames'):
        plan_replay([])


# ---- what the recording says about the on-board tracker -------------------------------------------------
def write_session(tmp_path, video_in_subdirectory=False, identity=None, broken=False):
    directory = tmp_path / 'recordings' / 'session-1'
    directory.mkdir(parents=True)
    video = directory / '000001.mov'
    video.write_bytes(b'')
    path = directory / 'session.json'
    if broken:
        path.write_text('{not json')
    else:
        path.write_text(json.dumps({
            'identity': identity if identity is not None else
                'board_hostname: hzhy\n'
                'mv_camera.width_px=1920\n'
                'tracker.yolo_conf_threshold=0.500000\n'
                'tracker.enable_dcf=false\n'
                'tracker.yolo_interval=4\n'
                'tracker.yolo_engine=/opt/drone_tracker/models/balloon_finetune.rknn\n'
                'tracker.yolo_engine path=/opt/drone_tracker/models/balloon_finetune.rknn sha256=ab12\n'
                'camera.fx=1333.3333333333333\n'
                'camera.cx=960\ncamera.cy=600\n',
            'fps': 60}))
    return str(video), path


def test_the_recording_session_is_read_from_next_to_the_video(tmp_path):
    video, _ = write_session(tmp_path)
    session = recording_session(video)
    assert session['camera.fx'] == '1333.3333333333333'
    assert session['tracker.yolo_conf_threshold'] == '0.500000'
    assert not any(' ' in key for key in session)          # report lines are not settings
    assert 'tracker.yolo_engine path' not in session        # not mistaken for the setting
    assert session['tracker.yolo_engine'] == '/opt/drone_tracker/models/balloon_finetune.rknn'


def test_a_session_file_one_directory_up_is_found_too(tmp_path):
    video = tmp_path / 'recordings' / 'clip.mov'
    video.parent.mkdir()
    video.write_bytes(b'')
    (tmp_path / 'session.json').write_text(json.dumps({'identity': 'camera.fx=2000\n'}))
    assert recording_session(str(video)) == {'camera.fx': '2000'}


def test_without_a_session_file_nothing_is_claimed(tmp_path):
    video = tmp_path / 'clip.mov'
    video.write_bytes(b'')
    assert recording_session(str(video)) == {}
    (tmp_path / 'session.json').write_text(json.dumps({'directory': '/var/lib/drone_tracker'}))
    assert recording_session(str(video)) == {}             # a session.json without an identity


def test_an_unreadable_session_file_is_ignored(tmp_path):
    video, _ = write_session(tmp_path, broken=True)
    assert recording_session(video) == {}


def test_board_tracker_settings_are_the_tracker_keys_of_the_session():
    session = {'camera.fx': '2000', 'tracker.yolo_interval': '4', 'tracker.yolo_engine': '/x/y.rknn',
               'tracker.nano_head': '/x/head.rknn',
               'tracker.yolo_recall_relax_ratio': '1.000000'}
    assert board_tracker_settings(session) == {'yolo_interval': '4', 'yolo_engine': '/x/y.rknn',
                                               'nano_head': '/x/head.rknn'}


def test_settings_the_node_names_differently_come_under_the_nodes_name():
    session = {'tracker.tracking_roi_scale_factor': '2.000000', 'tracker.yolo_target_class_id': '0'}
    settings = board_tracker_settings(session)
    assert settings == {'roi_scale_factor': '2.000000', 'target_class_id': '0'}
    assert differing_settings(settings, {'roi_scale_factor': 2.0, 'target_class_id': 0}) == []
    assert differing_settings(settings, {'roi_scale_factor': 3.0, 'target_class_id': 1}) == [
        ('roi_scale_factor', '2.000000', 3.0), ('target_class_id', '0', 1)]


def test_model_files_are_kept_but_never_counted_as_a_difference():
    board = {'yolo_engine': '/x/balloon_finetune.rknn', 'nano_head': '/x/head.rknn',
             'yolo_interval': '4'}
    current = {'yolo_engine': 'balloon_modelopt_int8.engine', 'nano_head': 'nanotrack_head_fp16.engine',
               'yolo_interval': 4}
    assert differing_settings(board, current) == []


def test_the_bag_names_the_on_board_software_revision(tmp_path):
    (tmp_path / 'bag').mkdir()
    assert bag_source_revision(str(tmp_path / 'bag')) is None          # no session.json
    (tmp_path / 'bag' / 'session.json').write_text(json.dumps(
        {'configuration': {'source_revision': '77f3bf0b77e5b078232ddc245a6ea01dc8913189'}}))
    assert bag_source_revision(str(tmp_path / 'bag')) == '77f3bf0b77e5b078232ddc245a6ea01dc8913189'
    (tmp_path / 'bag' / 'session.json').write_text('{"configuration": {}}')  # nothing named
    assert bag_source_revision(str(tmp_path / 'bag')) is None


def test_a_written_record_is_on_disk_before_the_trace_is_closed(tmp_path):
    path = tmp_path / 'trace.jsonl'
    writer = TraceWriter(str(path))
    writer.write({'type': 'header', 'x': 1})
    assert path.read_text() == '{"type":"header","x":1}\n'
    writer.close()


def test_the_trace_directory_is_made_when_it_does_not_exist(tmp_path):
    path = tmp_path / 'runs' / 'today' / 'trace.jsonl'
    TraceWriter(str(path)).write({'type': 'header'})
    assert path.exists()


def test_settings_that_mean_the_same_are_not_differences():
    board = {'yolo_conf_threshold': '0.500000', 'enable_dcf': 'false', 'yolo_interval': '4',
             'lost_max_count': '5', 'yolo_engine': '/x/y.rknn'}
    current = {'yolo_conf_threshold': 0.5, 'enable_dcf': False, 'yolo_interval': 4,
               'lost_max_count': 5, 'yolo_engine': 'other'}
    assert differing_settings(board, current) == []


def test_settings_that_differ_are_listed_with_both_values():
    board = {'yolo_conf_threshold': '0.500000', 'yolo_nms_threshold': '0.450000',
             'enable_dcf': 'false', 'yolo_interval': '4'}
    current = {'yolo_conf_threshold': 0.4, 'yolo_nms_threshold': 0.4, 'enable_dcf': True,
               'yolo_interval': 4}
    assert differing_settings(board, current) == [
        ('yolo_conf_threshold', '0.500000', 0.4), ('yolo_nms_threshold', '0.450000', 0.4),
        ('enable_dcf', 'false', True)]


def test_a_setting_the_replay_does_not_have_is_not_a_difference():
    assert differing_settings({'yolo_recall_relax_ratio': '1.000000'}, {}) == []


# ---- YoloEventSpy --------------------------------------------------------------------------------------
class Wall:
    def __init__(self, start=0.0):
        self.current = start

    def __call__(self):
        return self.current


def shared():
    return {'lock': threading.Lock(), 'frame_id': None, 'roi_info': None, 'process_new_frame': False,
            'new_detections': None, 'detection_ready': False, 'processed_frame_id': None,
            'exit_event': threading.Event()}


def test_a_detector_job_is_logged_with_its_result_and_its_latency():
    wall = Wall(10.0)
    original = shared()
    spy = YoloEventSpy(original, wall=wall)
    assert spy['lock'] is original['lock'] and spy.get('detection_ready') is False
    spy['frame_id'], spy['roi_info'] = 7, (10, 20, 320, 320)
    spy['process_new_frame'] = True
    wall.current = 10.025
    spy['new_detections'], spy['processed_frame_id'] = [[5, 6, 7, 8]], 7
    spy['detection_ready'] = True
    spy['detection_ready'], spy['process_new_frame'] = False, False      # the loop's bookkeeping
    assert len(spy.events) == 1
    event = spy.events[0]
    assert (event['frame_id'], event['roi'], event['detections']) == (7, (10, 20, 320, 320), [[5, 6, 7, 8]])
    assert (event['done'] - event['requested']) * 1e3 == pytest.approx(25.0)


def test_a_job_without_a_detection_is_logged_too():
    spy = YoloEventSpy(shared(), wall=Wall())
    spy['process_new_frame'] = True
    spy['detection_ready'] = True
    assert list(spy.events)[0]['detections'] is None


def test_the_result_flag_alone_never_logs_a_job_twice():
    wall = Wall(10.0)
    spy = YoloEventSpy(shared(), wall=wall)
    spy['frame_id'], spy['process_new_frame'] = 7, True
    spy['new_detections'], spy['processed_frame_id'], spy['detection_ready'] = [[5, 6, 7, 8]], 7, True
    spy['detection_ready'] = False
    spy['detection_ready'] = True                     # nobody asked for anything
    assert len(spy.events) == 1


def test_a_job_the_detector_thread_died_on_keeps_the_previous_jobs_result_out():
    """The base class's thread flags the result before clearing it when it dies; the flag
    must not turn the previous job's box into a detection on this frame."""
    wall = Wall(10.0)
    spy = YoloEventSpy(shared(), wall=wall)
    spy['frame_id'], spy['process_new_frame'] = 7, True
    spy['new_detections'], spy['processed_frame_id'], spy['detection_ready'] = [[5, 6, 7, 8]], 7, True
    spy['detection_ready'], spy['process_new_frame'] = False, False
    spy['frame_id'], spy['process_new_frame'] = 8, True
    # what trt_worker's exception path writes, in its order
    spy['detection_ready'], spy['new_detections'], spy['roi_info'] = True, None, None
    first, second = list(spy.events)
    assert first['completed'] is True and first['detections'] == [[5, 6, 7, 8]]
    assert second['completed'] is False and second['detections'] is None and second['frame_id'] == 8


def test_a_result_goes_with_the_oldest_request_when_the_next_one_is_already_waiting():
    """The loop may hand in the next frame while the detector thread is still on the previous
    one (full frame and tiles take longer than a frame): results come back in order."""
    wall = Wall(10.0)
    spy = YoloEventSpy(shared(), wall=wall)
    spy['frame_id'], spy['process_new_frame'] = 7, True            # frame 7 handed in
    spy['process_new_frame'] = False                               # the thread takes it
    wall.current = 10.005
    spy['frame_id'], spy['process_new_frame'] = 8, True            # frame 8 waits while 7 runs
    wall.current = 10.012
    spy['new_detections'], spy['processed_frame_id'], spy['detection_ready'] = None, 7, True   # 7: nothing found
    spy['detection_ready'], spy['process_new_frame'] = False, False
    wall.current = 10.020
    spy['new_detections'], spy['processed_frame_id'], spy['detection_ready'] = [[1, 2, 3, 4]], 8, True
    first, second = list(spy.events)
    assert (first['frame_id'], first['completed'], first['detections']) == (7, True, None)
    assert (first['requested'], first['done']) == (10.0, pytest.approx(10.012))
    assert (second['frame_id'], second['completed'], second['detections']) == (8, True, [[1, 2, 3, 4]])


def test_a_detector_that_dies_with_another_job_waiting_is_told_apart():
    wall = Wall(10.0)
    spy = YoloEventSpy(shared(), wall=wall)
    spy['frame_id'], spy['process_new_frame'] = 7, True
    spy['process_new_frame'] = False
    spy['frame_id'], spy['process_new_frame'] = 8, True            # waiting
    spy['detection_ready'], spy['new_detections'] = True, None     # the thread dies on frame 7
    first = list(spy.events)[0]
    assert (first['frame_id'], first['completed'], first['detections']) == (7, False, None)


def test_a_result_nobody_asked_for_is_not_a_job():
    spy = YoloEventSpy(shared(), wall=Wall())
    spy['detection_ready'] = True                  # e.g. the detector thread restarting
    assert not spy.events


def test_names_not_declared_is_sorted_and_skips_declared_names():
    assert names_not_declared(['b', 'a', 'known'], {'known'}) == ['a', 'b']


# ---- TraceWriter ---------------------------------------------------------------------------------------
def test_trace_holds_one_json_object_per_line_including_numpy_values(tmp_path):
    path = tmp_path / 'trace.jsonl'
    writer = TraceWriter(str(path))
    writer.write({'type': 'frame', 'box': (1.5, 2.0, 3.0, 4.0), 'index': np.int64(9),
                  'value': np.float32(0.25), 'array': np.array([1, 2])})
    writer.close()
    writer.close()                                 # closing twice is harmless
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records == [{'type': 'frame', 'box': [1.5, 2.0, 3.0, 4.0], 'index': 9, 'value': 0.25,
                        'array': [1, 2]}]
    assert writer.records == 1


# ---- load_replay_bag -----------------------------------------------------------------------------------
def ros_bag_writer():
    try:
        import rosbag2_py
        from rclpy.serialization import serialize_message
        from sensor_msgs.msg import Imu
        from std_msgs.msg import Header, String
    except ImportError:  # pragma: no cover - ROS 2 not installed
        pytest.skip('needs ROS 2 (rosbag2_py)')
    return rosbag2_py, serialize_message, Imu, Header, String


def write_bag(uri, *, gimbal_type='sensor_msgs/msg/Imu', with_gimbal=True, with_trigger=True):
    rosbag2_py, serialize_message, Imu, Header, String = ros_bag_writer()
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=uri, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))

    def topic(name, kind):
        writer.create_topic(rosbag2_py.TopicMetadata(
            id=0, name=name, type=kind, serialization_format='cdr'))

    def put(name, message, nanoseconds):
        writer.write(name, serialize_message(message), nanoseconds)    # Jazzy: (topic, data, time)

    if with_gimbal:
        topic('/fpv/gimbal', gimbal_type)
        for index, (seconds, nanoseconds, x, w) in enumerate(
                [(100, 0, 0.0, 1.0), (100, 500000000, 0.5, 0.5)]):
            message = Imu()
            message.header.stamp.sec = seconds
            message.header.stamp.nanosec = nanoseconds
            message.orientation.x, message.orientation.w = x, w
            put('/fpv/gimbal', message, 100500000000 + index)
    if with_trigger:
        topic('/fpv/tracker_trigger', 'std_msgs/msg/Header')
        for kind, seconds in (('ON', 99), ('OFF', 101)):
            message = Header()
            message.stamp.sec = seconds
            message.frame_id = kind
            put('/fpv/tracker_trigger', message, seconds * 10**9)
    # something else the replay must step over
    topic('/fpv/status', 'std_msgs/msg/String')
    message = String()
    message.data = 'x'
    put('/fpv/status', message, 0)
    writer.close()


def test_bag_gives_the_gimbal_samples_and_the_triggers(tmp_path):
    uri = str(tmp_path / 'bag')
    write_bag(uri)
    poses, triggers = load_replay_bag(uri)
    assert [(stamp, tuple(quat)) for stamp, quat in poses] == [
        (100.0, (0.0, 0.0, 0.0, 1.0)), (100.5, (0.5, 0.0, 0.0, 0.5))]
    assert triggers == [(99.0, 'ON'), (101.0, 'OFF')]
    # the storage file itself works as well as the bag directory
    assert load_replay_bag(uri + '/bag_0.db3')[1] == triggers


def test_a_bag_without_triggers_is_accepted(tmp_path):
    uri = str(tmp_path / 'bag')
    write_bag(uri, with_trigger=False)
    poses, triggers = load_replay_bag(uri)
    assert len(poses) == 2 and triggers == []


def test_a_bag_that_does_not_exist_is_reported(tmp_path):
    with pytest.raises(ReplayError, match='does not exist'):
        load_replay_bag(str(tmp_path / 'nowhere'))


def test_a_gimbal_topic_of_another_type_is_reported(tmp_path):
    uri = str(tmp_path / 'bag')
    write_bag(uri, gimbal_type='geometry_msgs/msg/PoseStamped')
    with pytest.raises(ReplayError, match='/fpv/gimbal is'):
        load_replay_bag(uri)


def test_a_bag_without_the_gimbal_topic_is_reported(tmp_path):
    uri = str(tmp_path / 'bag')
    write_bag(uri, with_gimbal=False)
    with pytest.raises(ReplayError, match='/fpv/gimbal is None'):
        load_replay_bag(uri)


def test_a_trigger_topic_of_another_type_is_reported(tmp_path):
    uri = str(tmp_path / 'bag')
    write_bag(uri)
    storage = uri + '/bag_0.db3'
    import sqlite3
    connection = sqlite3.connect(storage)
    connection.execute("update topics set type='std_msgs/msg/String' where name='/fpv/tracker_trigger'")
    connection.commit()
    connection.close()
    with pytest.raises(ReplayError, match='/fpv/tracker_trigger is'):
        load_replay_bag(storage)
