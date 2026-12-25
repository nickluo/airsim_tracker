"""video_source: reading MVVideo-format recordings and handing out their frames at the recorded pace."""
import os
import shutil
import subprocess
import threading

import numpy as np
import pytest

from airsim_tracker import video_source
from airsim_tracker.video_source import (
    PacedFrames, ReplayClock, VideoError, VideoInfo, VideoReader, probe_video)

pytestmark = pytest.mark.skipif(
    shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None,
    reason='needs the ffmpeg and ffprobe programs')


def frames(count, width=64, height=48):
    """`count` 8-bit frames, each a flat grey level with a bright marker that moves right."""
    out = []
    for index in range(count):
        frame = np.full((height, width), 40 + index % 7, np.uint8)
        frame[9:15, 8 + index:14 + index] = 255
        out.append(frame)
    return out


def mux(image_dir, path, artist=None, framerate=20, codec=('-c:v', 'copy'), extra=()):
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-framerate', str(framerate),
               '-i', os.path.join(image_dir, '%03d.jpg'), *codec]
    if artist is not None:
        command += ['-metadata', 'artist=' + str(artist)]
    command += [*extra, path]
    subprocess.run(command, check=True)


def make_video(tmp_path, count=6, artist=None, **kwargs):
    images = tmp_path / 'images'
    images.mkdir()
    source = frames(count)
    for index, frame in enumerate(source):
        assert import_cv2().imwrite(str(images / ('%03d.jpg' % index)), frame)
    path = str(tmp_path / 'clip.mov')
    mux(str(images), path, artist=artist, **kwargs)
    return path, source


def import_cv2():
    import cv2
    return cv2


ARTIST = 1798001360003933


def test_probe_reads_size_frames_and_capture_times(tmp_path):
    path, _ = make_video(tmp_path, count=6, artist=ARTIST)
    info = probe_video(path)
    assert (info.codec, info.width, info.height) == ('mjpeg', 64, 48)
    assert info.start_time_us == ARTIST
    assert info.frame_count == 6
    assert info.times_us == [ARTIST + index * 50000 for index in range(6)]
    assert info.duration == pytest.approx(0.25)


def test_probe_without_start_time_times_frames_from_zero(tmp_path):
    path, _ = make_video(tmp_path, count=3, artist=None)
    info = probe_video(path)
    assert info.start_time_us is None
    assert info.times_us == [0, 50000, 100000]


def test_probe_keeps_variable_frame_times(tmp_path):
    path, _ = make_video(tmp_path, count=4, artist=ARTIST)
    listing = tmp_path / 'list.txt'
    listing.write_text("file 'images/000.jpg'\nduration 0.1\nfile 'images/001.jpg'\nduration 0.04\n"
                       "file 'images/002.jpg'\nduration 0.25\nfile 'images/003.jpg'\n")
    retimed = str(tmp_path / 'retimed.mov')
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                    '-i', str(listing), '-c:v', 'copy', '-video_track_timescale', '1000000',
                    '-metadata', 'artist=' + str(ARTIST), retimed], check=True)
    packets = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts',
         '-of', 'csv=p=0', retimed], check=True, capture_output=True, text=True).stdout.split()
    info = probe_video(retimed)
    assert info.times_us == [ARTIST + int(pts) for pts in packets]
    intervals = np.diff(info.times_us)
    assert intervals.min() < 60000 and intervals.max() > 200000    # not a constant frame rate


def test_probe_rejects_other_codecs(tmp_path):
    path, _ = make_video(tmp_path, count=4, artist=ARTIST, codec=('-c:v', 'libx264', '-pix_fmt', 'yuv420p'))
    with pytest.raises(VideoError, match='codec is .h264., expected mjpeg'):
        probe_video(path)


def test_probe_reports_a_missing_file():
    with pytest.raises(VideoError, match='ffprobe failed'):
        probe_video('/nonexistent/recording.mov')


def test_probe_rejects_an_artist_tag_that_is_not_a_time(tmp_path):
    path, _ = make_video(tmp_path, count=2, artist='someone')
    with pytest.raises(VideoError, match='artist'):
        probe_video(path)


def test_probe_waives_the_artist_tag_for_a_caller_that_supplies_the_start(tmp_path):
    path, _ = make_video(tmp_path, count=3, artist='someone')
    info = probe_video(path, require_start=False)
    assert info.start_time_us is None and info.times_us == [0, 50000, 100000]


def test_reader_returns_every_frame_with_its_luma(tmp_path):
    path, source = make_video(tmp_path, count=6, artist=ARTIST)
    reader = VideoReader(probe_video(path))
    try:
        for index, expected in enumerate(source):
            frame = reader.read(index)
            # luma comes through JPEG: the flat level within 2, the marker clearly bright
            assert frame.shape == (48, 64) and frame.dtype == np.uint8
            assert abs(int(frame[40, 50]) - int(expected[40, 50])) <= 2
            assert frame[11, 10 + index] >= 210
    finally:
        reader.close()


def test_reader_skips_frames_and_ends_past_the_last(tmp_path):
    path, source = make_video(tmp_path, count=8, artist=ARTIST)
    reader = VideoReader(probe_video(path))
    assert reader.read(0) is not None
    assert reader.next_index == 1
    second = reader.read(4)                       # frames 1..3 are skipped
    assert reader.next_index == 5
    assert second[11, 14] >= 210                  # the marker of frame 4 (columns 12..18)
    last = reader.read(7)
    assert last[11, 17] >= 210
    assert reader.read(8) is None                 # past the end
    assert reader.read(100) is None
    reader.close()


def test_reader_refuses_to_go_back(tmp_path):
    path, _ = make_video(tmp_path, count=5, artist=ARTIST)
    reader = VideoReader(probe_video(path))
    try:
        reader.read(2)
        with pytest.raises(VideoError, match='already passed'):
            reader.read(1)
    finally:
        reader.close()


def test_reader_refuses_a_stream_that_ends_early(tmp_path):
    path, _ = make_video(tmp_path, count=6, artist=ARTIST)
    info = probe_video(path)
    listed_more = VideoInfo(info.path, info.codec, info.width, info.height, info.start_time_us,
                            info.times_us + [info.times_us[-1] + 50000] * 3, info.time_base)
    reader = VideoReader(listed_more)
    try:
        with pytest.raises(VideoError, match='decoded 6 frames, the container lists 9'):
            index = 0
            while reader.read(index) is not None:
                index += 1
    finally:
        reader.close()


def test_reader_refuses_a_stream_with_more_frames_than_listed(tmp_path):
    path, _ = make_video(tmp_path, count=6, artist=ARTIST)
    info = probe_video(path)
    listed_fewer = VideoInfo(info.path, info.codec, info.width, info.height, info.start_time_us,
                             info.times_us[:4], info.time_base)
    reader = VideoReader(listed_fewer)
    try:
        with pytest.raises(VideoError, match='more than the 4 frames'):
            index = 0
            while reader.read(index) is not None:
                index += 1
    finally:
        reader.close()


def test_a_reader_started_at_a_frame_sees_exactly_the_frames_from_there(tmp_path):
    path, source = make_video(tmp_path, count=12, artist=ARTIST)
    info = probe_video(path)
    whole = VideoReader(info)
    reference = [whole.read(index) for index in range(12)]
    whole.close()
    for start in (1, 2, 5, 11):
        reader = VideoReader(info, start_index=start)
        assert reader.next_index == start
        for index in range(start, 12):
            assert np.array_equal(reader.read(index), reference[index]), (start, index)
        assert reader.read(12) is None                 # the count check ran: exactly the listed frames
        reader.close()
        with pytest.raises(VideoError, match='outside'):
            VideoReader(info, start_index=12)


def test_a_reader_started_at_a_frame_cannot_go_back(tmp_path):
    path, _ = make_video(tmp_path, count=6, artist=ARTIST)
    reader = VideoReader(probe_video(path), start_index=3)
    try:
        with pytest.raises(VideoError, match='already passed'):
            reader.read(2)
    finally:
        reader.close()


def test_a_reader_started_at_a_frame_still_refuses_a_stream_that_ends_early(tmp_path):
    path, _ = make_video(tmp_path, count=6, artist=ARTIST)
    info = probe_video(path)
    more_listed = VideoInfo(info.path, info.codec, info.width, info.height, info.start_time_us,
                            info.times_us + [info.times_us[-1] + 50000] * 2, info.time_base)
    reader = VideoReader(more_listed, start_index=4)
    try:
        assert reader.read(4) is not None and reader.read(5) is not None
        with pytest.raises(VideoError, match='decoded 2 frames, the container lists 4'):
            reader.read(6)
    finally:
        reader.close()


def test_microsecond_times_round_half_away_from_zero():
    from airsim_tracker.video_source import _rescale_microseconds
    assert _rescale_microseconds(1798001360003933, 1, 1_000_000) == 1798001360003933   # exact
    assert _rescale_microseconds(1, 1, 90_000) == 11          # 11.11 us
    assert _rescale_microseconds(1, 1, 2_000_000) == 1        # half a microsecond rounds up
    assert _rescale_microseconds(3, 1, 2_000_000) == 2        # 1.5 -> 2
    assert _rescale_microseconds(1, 1001, 90_000_000) == 11   # 11.122 us


def test_the_passthrough_flag_follows_the_ffmpeg_version():
    assert video_source._passthrough_flags(6) == ['-fps_mode', 'passthrough']
    assert video_source._passthrough_flags(10) == ['-fps_mode', 'passthrough']
    assert video_source._passthrough_flags(4) == ['-vsync', '0']


def fake_probe(monkeypatch, tmp_path, stream=None, packets='0\n', tags=None):
    # probe_video() on canned ffprobe answers
    import json as json_module
    stream = dict({'codec_type': 'video', 'codec_name': 'mjpeg', 'width': 64, 'height': 48,
                   'time_base': '1/1000000'}, **(stream or {}))
    answers = [json_module.dumps({'streams': [stream], 'format': {'tags': tags or {}}}), packets]
    monkeypatch.setattr(video_source, '_run', lambda command: answers.pop(0))
    return probe_video(str(tmp_path / 'canned.mov'))


def test_probe_refuses_repeated_packet_times(monkeypatch, tmp_path):
    with pytest.raises(VideoError, match='not strictly increasing'):
        fake_probe(monkeypatch, tmp_path, packets='0\n50000\n50000\n100000\n')


def test_probe_refuses_a_packet_without_a_time(monkeypatch, tmp_path):
    with pytest.raises(VideoError, match='no pts'):
        fake_probe(monkeypatch, tmp_path, packets='0\nN/A\n')


def test_probe_refuses_no_frames(monkeypatch, tmp_path):
    with pytest.raises(VideoError, match='no video frames'):
        fake_probe(monkeypatch, tmp_path, packets='')
    with pytest.raises(VideoError, match='no video stream'):
        fake_probe(monkeypatch, tmp_path, stream={'codec_type': 'audio'})


def test_probe_refuses_an_impossible_size_or_time_base(monkeypatch, tmp_path):
    with pytest.raises(VideoError, match='invalid frame size 0x48'):
        fake_probe(monkeypatch, tmp_path, stream={'width': 0})
    with pytest.raises(VideoError, match='invalid time base 1/0'):
        fake_probe(monkeypatch, tmp_path, stream={'time_base': '1/0'})


def test_probe_reads_the_start_time_from_the_artist_tag(monkeypatch, tmp_path):
    info = fake_probe(monkeypatch, tmp_path, packets='0\n40000\n90000\n', tags={'artist': ' 42 '})
    assert info.start_time_us == 42 and info.times_us == [42, 40042, 90042]
    assert info.frame_count == 3 and info.duration == pytest.approx(0.09)


class FakeDecoder:
    """What VideoReader needs of its ffmpeg child: two frames of bytes, then a bad exit."""

    def __init__(self, frames, status):
        import io
        self.stdout = io.BytesIO(b''.join(frames))
        self.status, self.killed = status, False

    def wait(self, timeout=None):
        return self.status

    def kill(self):
        self.killed = True


def test_a_decoder_that_exits_badly_is_reported_with_its_last_words(tmp_path, monkeypatch):
    path, _ = make_video(tmp_path, count=4, artist=ARTIST)
    info = probe_video(path)
    process = FakeDecoder([bytes([7]) * 64 * 48] * 2, 1)
    monkeypatch.setattr(video_source.subprocess, 'Popen', lambda *args, **kwargs: process)
    reader = VideoReader(info, passthrough_flags=['-vsync', '0'])
    monkeypatch.setattr(reader, '_last_stderr', lambda: 'mjpeg: bogus frame')
    assert reader.read(0) is not None and reader.read(1) is not None
    with pytest.raises(VideoError, match=r'ffmpeg exited with status 1: mjpeg: bogus frame'):
        reader.read(2)
    assert reader.read(3) is None                 # ended: nothing more to get


def test_a_clock_with_an_impossible_start_is_refused():
    with pytest.raises(ValueError, match='finite'):
        ReplayClock(float('nan'), wall=FakeWall())
    with pytest.raises(ValueError, match='finite'):
        ReplayClock(float('inf'), wall=FakeWall())


def test_closing_the_reader_early_is_clean(tmp_path):
    path, _ = make_video(tmp_path, count=6, artist=ARTIST)
    reader = VideoReader(probe_video(path))
    assert reader.read(0) is not None
    reader.close()                                     # closing twice is harmless
    assert reader.close() == 0


class FakeWall:
    def __init__(self, start=100.0):
        self.now = start

    def __call__(self):
        return self.now


def test_clock_maps_wall_time_on_the_recorded_axis():
    wall = FakeWall()
    clock = ReplayClock(1000.0, rate=2.0, wall=wall)
    assert clock.now() == 1000.0
    wall.now += 1.5
    assert clock.now() == 1003.0
    assert clock.seconds_until(1003.1) == pytest.approx(0.05)    # wall seconds
    assert clock.seconds_until(1000.0) == 0.0


@pytest.mark.parametrize('rate', [0.0, -1.0, float('nan'), float('inf')])
def test_clock_rate_must_be_positive_and_finite(rate):
    with pytest.raises(ValueError):
        ReplayClock(1.0, rate=rate, wall=FakeWall())


class FakeReader:
    """Hands out the frame index itself; remembers what was asked for."""

    def __init__(self, count):
        self.count, self.next_index, self.asked = count, 0, []

    def read(self, index):
        self.asked.append(index)
        if index >= self.count:
            return None
        self.next_index = index + 1
        return index


class FakeClock:
    """Stands in for ReplayClock inside PacedFrames; time only moves in sleep()."""

    def __init__(self, now):
        self.current, self.sleeps = now, []

    def now(self):
        return self.current

    def seconds_until(self, recorded):
        return max(0.0, recorded - self.current)


def paced(frames_count, times, clock, stop=None, **window):
    reader = FakeReader(frames_count)
    source = PacedFrames(reader, [t * 1e6 for t in times], clock, stop_event=stop, **window)
    return source, reader


@pytest.fixture
def sleep(monkeypatch):
    """time.sleep() advances the fake clock; `sleep.jump(seconds)` moves it by hand."""
    clock_holder = {}

    def install(clock):
        clock_holder['clock'] = clock

        def fake(seconds):
            assert 0 < seconds <= PacedFrames.MAX_SLEEP
            clock.sleeps.append(seconds)
            clock.current += seconds
        monkeypatch.setattr(video_source.time, 'sleep', fake)
        return clock
    return install


TIMES = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5]


def test_on_time_every_frame_is_handed_out_once(sleep):
    source, reader = paced(6, TIMES, sleep(FakeClock(10.0)))
    out = []
    while True:
        got = source.next_frame()
        if got is None:
            break
        out.append(got)
    assert out == [(index, pytest.approx(TIMES[index]), index) for index in range(6)]
    assert source.skipped == 0 and source.returned == 6 and source.finished
    assert reader.asked == list(range(6))
    assert source.next_frame() is None                    # stays over


def test_a_slow_caller_gets_the_newest_frame_and_never_falls_behind(sleep):
    clock = sleep(FakeClock(10.0))
    source, reader = paced(6, TIMES, clock)
    assert source.next_frame() == (0, 10.0, 0)
    clock.current = 10.35                                # the caller was busy for 350 ms
    assert source.next_frame() == (3, pytest.approx(10.3), 3)
    assert source.skipped == 2                           # frames 1 and 2 came and went
    clock.current = 10.9
    assert source.next_frame() == (5, pytest.approx(10.5), 5)
    assert source.next_frame() is None
    assert source.skipped == 3 and reader.asked == [0, 3, 5]


def test_a_frame_that_is_not_due_yet_is_waited_for(sleep):
    clock = sleep(FakeClock(10.0))
    source, _ = paced(6, TIMES, clock)
    assert source.next_frame() == (0, 10.0, 0)
    assert source.next_frame() == (1, pytest.approx(10.1), 1)
    assert sum(clock.sleeps) == pytest.approx(0.1, abs=1e-4)   # waited exactly until the frame's time


def test_waiting_is_sliced_so_a_stop_is_seen_through_a_gap(sleep):
    clock = sleep(FakeClock(10.0))
    source, _ = paced(3, [10.0, 12.0, 12.1], clock)
    assert source.next_frame() == (0, 10.0, 0)
    assert source.next_frame() == (1, 12.0, 1)
    assert max(clock.sleeps) <= PacedFrames.MAX_SLEEP and len(clock.sleeps) >= 40


def test_window_limits_the_frames_and_does_not_count_the_earlier_ones_as_skipped(sleep):
    clock = sleep(FakeClock(10.0))
    source, reader = paced(6, TIMES, clock, start_time=10.2, end_time=10.4)
    assert source.window == (10.2, 10.4) and source.frame_count == 3
    assert source.next_frame() == (2, 10.2, 2)           # 10.2 is not due at 10.0: waited for
    assert source.skipped == 0                            # frames 0 and 1 are before the window
    assert [source.next_frame() for _ in range(2)] == [(3, pytest.approx(10.3), 3), (4, pytest.approx(10.4), 4)]
    assert source.next_frame() is None and source.skipped == 0
    assert reader.asked == [2, 3, 4]


def test_a_stride_delivers_every_n_th_frame_and_counts_nothing_as_skipped(sleep):
    clock = sleep(FakeClock(10.0))
    reader = FakeReader(6)
    source = PacedFrames(reader, [t * 1e6 for t in TIMES], clock, stride=2)
    assert (source.frame_count, source.delivery_count) == (6, 3)   # the window is all six frames; three are due
    delivered = []
    while True:
        got = source.next_frame()
        if got is None:
            break
        delivered.append(got[2])
    assert delivered == [0, 2, 4] and source.window == (pytest.approx(10.0), pytest.approx(10.4))
    assert source.skipped == 0 and reader.asked == [0, 2, 4]


def test_priming_passes_the_frames_before_the_window_without_counting_them(sleep):
    clock = sleep(FakeClock(10.0))
    reader = FakeReader(6)
    source = PacedFrames(reader, [t * 1e6 for t in TIMES], clock, start_time=10.2, end_time=10.4)
    assert source.first_frame == 2
    source.prime()                                    # done before the clock reaches the window
    assert reader.next_index == 2 and reader.asked == [1]
    assert source.skipped == 0 and source.count_due(10.0) == 0
    assert source.count_due(10.25) == 1 and source.count_due(10.4) == 3 and source.count_due(11.0) == 3


def test_pacing_starts_on_time_when_the_decoder_was_primed(sleep):
    clock = sleep(FakeClock(10.0))
    reader = FakeReader(6)
    source = PacedFrames(reader, [t * 1e6 for t in TIMES], clock, start_time=10.1)
    source.prime()
    clock.current = 10.1                             # the window's first frame is due right now
    assert source.next_frame() == (1, pytest.approx(10.1), 1) and source.skipped == 0


def test_window_bounds():
    times = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5]
    assert PacedFrames.bounds(times) == (0, 6)
    assert PacedFrames.bounds(times, 10.1, 10.3) == (1, 4)
    assert PacedFrames.bounds(times, 10.05, 10.34) == (1, 4)
    with pytest.raises(ValueError, match='no frame'):
        PacedFrames.bounds(times, 10.6)


def test_the_window_frame_count_does_not_depend_on_the_stride():
    times_us = [t * 1e6 for t in TIMES]
    assert PacedFrames(FakeReader(6), times_us, FakeClock(10.0)).frame_count == 6
    assert PacedFrames(FakeReader(6), times_us, FakeClock(10.0), stride=2).frame_count == 6   # not 5
    assert PacedFrames(FakeReader(6), times_us, FakeClock(10.0), stride=3).frame_count == 6   # not 4


@pytest.mark.parametrize('stride', [0, -2, 1.5])
def test_a_stride_must_be_a_positive_whole_number(stride):
    with pytest.raises(ValueError, match='stride'):
        PacedFrames(FakeReader(6), [t * 1e6 for t in TIMES], FakeClock(10.0), stride=stride)


def test_a_window_without_frames_is_refused():
    with pytest.raises(ValueError, match='no frame'):
        paced(6, TIMES, FakeClock(10.0), start_time=10.6)


def test_a_stop_request_ends_the_delivery(sleep):
    clock = sleep(FakeClock(10.0))
    stop = threading.Event()
    source, _ = paced(6, TIMES, clock, stop=stop)
    assert source.next_frame() == (0, 10.0, 0)
    stop.set()
    assert source.next_frame() is None and source.finished


def test_a_reader_that_runs_out_ends_the_delivery(sleep):
    clock = sleep(FakeClock(10.0))
    source = PacedFrames(FakeReader(2), [t * 1e6 for t in TIMES], clock)
    assert source.next_frame() == (0, 10.0, 0)
    assert source.next_frame() == (1, 10.1, 1)
    clock.current = 10.3
    assert source.next_frame() is None and source.finished
