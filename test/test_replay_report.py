"""tools/replay_report.py: what it makes of a replay trace, without ROS or a GPU."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs the ffmpeg program')


@pytest.fixture(scope='module')
def report():
    spec = importlib.util.spec_from_file_location('replay_report', ROOT / 'tools' / 'replay_report.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def recording(tmp_path_factory):
    """A ten-frame recording and the trace of a replay that tracked from frame 5 and skipped frame 3."""
    directory = tmp_path_factory.mktemp('replay_report')
    images = directory / 'images'
    images.mkdir()
    for index in range(10):
        assert import_cv2().imwrite(str(images / ('%03d.jpg' % index)), np.full((48, 64), 60, np.uint8))
    video = str(directory / 'clip.mov')
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-framerate', '25', '-i',
                    str(images / '%03d.jpg'), '-c:v', 'copy', '-metadata', 'artist=1798001360003933', video],
                   check=True)
    first_us = 1798001360003933
    records = [{'type': 'header', 'video': video, 'bag': None, 'parameters': {'yolo_interval': 4},
                'on_board_tracker': {}, 'triggers': [
                    {'t': (first_us - 500000) * 1e-6, 'kind': 'ON'},
                    {'t': (first_us + 160000) * 1e-6, 'kind': 'MISSION'},
                    {'t': (first_us + 1200000) * 1e-6, 'kind': 'OFF'}]}]
    for index in range(10):
        if index == 3:
            continue                                   # the tracker was busy: frame skipped
        tracked = index >= 5
        records.append({'type': 'frame', 't': (first_us + index * 40000) * 1e-6, 'frame': index,
                        'state': 2 if tracked else 0, 'tracking': tracked,
                        'tracker_box': [20, 10, 8, 8] if tracked else None,
                        'bbox': [20, 10, 8, 8] if tracked else None, 'published': tracked,
                        'reanchored': index == 5, 'pose': False, 'yolo_lost': 0, 'jump_counter': 0,
                        'wait_ms': 10.0, 'read_ms': 0.2, 'proc_ms': 30.0 if index == 5 else 2.0})
        if index in (0, 5):
            records.append({'type': 'yolo', 'frame': index, 'detections': [[20, 10, 8, 8]] if index == 5 else None,
                            'roi': None, 'latency_ms': 12.0, 'served_frame': index + 1})
    records.append({'type': 'summary', 'error': None, 'frames': 10, 'deliverable': 10, 'processed': 9,
                    'skipped': 1, 'undelivered': 0, 'detector_deaths': 0, 'yolo_jobs': 2,
                    'yolo_detections': 1, 'warmup_ms': 5.0,
                    'proc_ms': {'mean': 5.3, 'p95': 28.0, 'max': 30.0}})
    trace = directory / 'trace.jsonl'
    trace.write_text(''.join(json.dumps(record) + '\n' for record in records))
    return trace


def import_cv2():
    import cv2
    return cv2


def test_the_trace_is_read_per_video_frame(report, recording):
    run = report.load(str(recording))
    assert len(run['per_frame']) == 10 and run['video'].width == 64
    assert [item['frame'] is not None for item in run['per_frame']] == [
        True, True, True, False, True, True, True, True, True, True]
    assert run['mission'] == pytest.approx(1798001360.163933, abs=1e-6)
    assert run['summary']['processed'] == 9


def test_counts_presence_and_timing(report, recording):
    run = report.load(str(recording))
    series = report.series_of(run)
    series['mission_t'] = run['mission'] - run['start']
    result = report.metrics(run, series)
    assert result['counts'] == {'both': 0, 'on_board_only': 0, 'replay_only': 5, 'neither': 5,
                                'not_processed': 1, 'not_due': 0}
    box = result['replay_box']
    assert (box['first_frame'], box['last_frame'], box['segments']) == (5, 9, [[5, 9]])
    assert box['first_t'] == pytest.approx(5 * 0.04)
    assert box['first_t_after_mission_s'] == pytest.approx(0.2 - 0.16, abs=1e-5)   # first box after MISSION
    assert result['on_board_box'] is None and 'agreement' not in result
    assert result['replay_run']['skipped'] == 1 and result['replay_run']['error'] is None
    timing = result['timing_ms']['frame_processing']
    assert (timing['n'], timing['median'], timing['max']) == (9, 2.0, 30.0) and timing['p90'] == pytest.approx(7.6)
    assert result['slowest_frames'][0]['frame'] == 5 and result['slowest_frames'][0]['reanchored']
    assert result['per_second'][0]['replay_box'] == 5 and result['per_second'][0]['frames'] == 10


def test_frames_a_stride_skips_are_not_counted_as_missed(report, recording):
    """With frame_stride 2 the odd frames are not due to the replay; only frame 3 of the
    undelivered ones is, and it is not odd ... so only a frame that was due and skipped counts."""
    run = report.load(str(recording))
    run['header']['stride'] = 2
    # what the node does at stride 2: the odd frames are never handed to the frame loop
    for item in run['per_frame']:
        if item['frame'] is not None and item['frame']['frame'] % 2 == 1:
            item['frame'] = None
    deliverable = np.zeros(10, dtype=bool)
    deliverable[0:10:2] = True
    run['deliverable'] = deliverable
    series = report.series_of(run)
    series['mission_t'] = run['mission'] - run['start']
    result = report.metrics(run, series)
    assert result['counts']['not_processed'] == 0          # frame 3 is odd: not due at all
    assert result['counts']['not_due'] == 5
    assert '| not due to the replay by design (other stride positions, or outside the replayed ' \
           'stretch) | 5 |' in report.markdown(result)


def test_a_missing_bag_is_said_out_loud(report, recording, tmp_path, capsys):
    trace = tmp_path / 'trace.jsonl'
    records = [json.loads(line) for line in recording.read_text().splitlines()]
    records[0]['bag'] = str(tmp_path / 'gone')
    trace.write_text(''.join(json.dumps(record) + '\n' for record in records))
    report.load(str(trace))
    assert 'WARNING: the bag of the replay is not there any more' in capsys.readouterr().err


def test_agreement_between_the_two_trackers(report, recording):
    run = report.load(str(recording))
    for item in run['per_frame']:                     # an on-board box 3 px right of the replay's
        if item['frame'] and item['frame']['published']:
            item['on_board'] = (23.0, 10.0, 10.0, 8.0)
    series = report.series_of(run)
    result = report.metrics(run, series)
    assert result['counts']['both'] == 5
    agreement = result['agreement']
    assert agreement['centre_distance_px']['median'] == pytest.approx(4.0)   # (24,14) against (28,14)
    assert agreement['width_ratio_replay_over_on_board']['median'] == pytest.approx(0.8)
    assert agreement['dx_px']['median'] == pytest.approx(-4.0) and agreement['dy_px']['median'] == 0.0
    assert result['centre_step_where_both_px_per_frame']['replay']['median'] == 0.0
    text = report.markdown(result)
    assert 'the centres are 4.0 px apart' in text and '0.80x as wide' in text


def test_lag_is_the_shift_that_fits_best(report):
    on_board = [None if index < 2 else (10.0 + 4 * (index - 2), 5.0, 8.0, 8.0) for index in range(30)]
    shifted = [None if index < 4 else (10.0 + 4 * (index - 4), 5.0, 8.0, 8.0) for index in range(30)]
    assert report.lag(on_board, shifted) == (2, 0.0)   # the second track is the first, 2 frames late


def test_spans_and_stats(report):
    assert report.spans([0, 1, 1, 0, 1]) == [(1, 2), (4, 4)]
    assert report.spans([]) == []
    assert report.stats([]) is None
    assert report.stats([3, 1, 2]) == {'n': 3, 'median': 2.0, 'p90': 2.8, 'max': 3.0}   # numpy percentiles


def test_the_report_is_written(report, recording, tmp_path):
    pytest.importorskip('matplotlib')
    assert report.main(['--trace', str(recording), '--out', str(tmp_path), '--lang', 'zh']) == 0
    assert json.loads((tmp_path / 'metrics.json').read_text())['counts']['replay_only'] == 5
    assert '| only the replay has a box | 5 |' in (tmp_path / 'metrics.md').read_text()
    assert (tmp_path / 'timeline.png').stat().st_size > 1000
    assert report.main(['--trace', str(recording), '--out', str(tmp_path), '--video', '--lang', 'en']) == 0
    probe = json.loads(subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
         'stream=nb_read_frames,width,height:format=duration', '-of', 'json', str(tmp_path / 'review.mp4')],
        check=True, capture_output=True, text=True).stdout)
    assert int(probe['streams'][0]['nb_read_frames']) == 10
    assert (probe['streams'][0]['width'], probe['streams'][0]['height']) == (1920, 740)   # 600 + 5 text lines
    assert float(probe['format']['duration']) == pytest.approx(0.4, abs=0.01)   # ten frames at 25 fps


def test_the_review_video_draws_each_box_in_its_own_colour(report, recording, tmp_path):
    import cv2
    pytest.importorskip('matplotlib')
    # frames from 5 on carry a published box and a tracker box (both (20, 10, 8, 8) here)
    assert report.main(['--trace', str(recording), '--out', str(tmp_path), '--video']) == 0
    video = cv2.VideoCapture(str(tmp_path / 'review.mp4'), cv2.CAP_FFMPEG)   # not the default backend here
    for _ in range(8):                          # frames in order (variable-rate video: no seeking)
        ok, frame = video.read()
    video.release()
    assert ok
    zoomed = frame[140:, 960:].astype(int)       # right-hand panel of frame 7, under the text bar

    blue, green, red = (zoomed[:, :, channel] for channel in range(3))
    orange = int(((red > 170) & (green < 170) & (blue < 120)).sum())      # #f47230
    teal = int(((green > 120) & (green > red + 70) & (blue > red + 70) & (blue < green)).sum())   # #00b894
    assert orange > 80                          # thick, on the published box (a 16 px box in this clip)
    assert teal > 20                            # dashed, on the tracker box (under the orange)
    assert not np.array_equal(report.PUBLISHED, report.TRACKER) and not np.array_equal(report.ON_BOARD, report.PUBLISHED)


def test_a_file_that_is_not_a_trace_is_refused(report, tmp_path):
    (tmp_path / 'x.jsonl').write_text('{"type": "frame"}\n')
    with pytest.raises(SystemExit, match='not a replay trace'):
        report.load(str(tmp_path / 'x.jsonl'))
