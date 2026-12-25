# -*- coding: utf-8 -*-
"""Video frame source for replaying drone_tracker recordings through the tracker.

The recordings are what drone_tracker's MVVideo reads (drone_tracker/src/mv_camera/mv_video.cpp
and mjpeg_writer.cpp): one Motion-JPEG stream in a QuickTime container, every packet a complete
frame, and the container tag "Artist" holding the capture time of the first frame in unix
microseconds. The capture time of a frame is that start time plus the packet's pts, so a video
and the rosbag recorded next to it share one clock.

Nothing here needs ROS, TensorRT or a GPU: frames are decoded by an ffmpeg child process and
delivered as the luma plane, which is what the tracker works on anyway (the simulator camera is
captured grayscale and the on-board decoder keeps only the luma plane).
"""
import bisect
import json
import subprocess
import tempfile
import time

import numpy as np


class VideoError(RuntimeError):
    """The video cannot be read, or is not in the expected format."""


def _run(command):
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as error:
        raise VideoError(f'cannot run {command[0]}: {error}') from error
    if result.returncode != 0:
        message = result.stderr.decode(errors='replace').strip()
        raise VideoError(f'{command[0]} failed ({result.returncode}): {message[-500:]}')
    return result.stdout.decode()


def _rescale_microseconds(pts, time_base_num, time_base_den):
    """pts (in the stream time base) to microseconds, rounded half away from zero like
    av_rescale_q, in integer arithmetic: the start time is ~1.8e15 us, beyond what a float
    resolves to the microsecond."""
    numerator = 2 * pts * time_base_num * 1_000_000 + time_base_den
    return numerator // (2 * time_base_den)


class VideoInfo:
    """What probe_video() found out about a recording."""

    def __init__(self, path, codec, width, height, start_time_us, times_us, time_base):
        self.path = path
        self.codec = codec
        self.width = int(width)
        self.height = int(height)
        #: capture time of the first frame in unix microseconds, or None when the container
        #: carries no "Artist" tag (times_us are then relative to the first frame).
        self.start_time_us = start_time_us
        #: capture time of every frame in microseconds, ascending.
        self.times_us = times_us
        self.time_base = time_base

    @property
    def frame_count(self):
        return len(self.times_us)

    @property
    def duration(self):
        """seconds between the first and the last frame."""
        return (self.times_us[-1] - self.times_us[0]) * 1e-6 if self.times_us else 0.0


def probe_video(path, require_start=True):
    """Read the structure of an MVVideo-format recording: codec, size, start time, frame times.

    Every packet of an intra-only codec is one frame, so the packet pts list is the frame time
    list; VideoReader later checks that the decoder produces exactly that many frames. With
    require_start=False a container tag "artist" that is not a time is ignored: the frame times
    are then relative to the first frame, for a caller that supplies the start itself.
    """
    document = json.loads(_run(
        ['ffprobe', '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', path]))
    streams = [stream for stream in document.get('streams', []) if stream.get('codec_type') == 'video']
    if not streams:
        raise VideoError(f'{path}: no video stream')
    stream = streams[0]
    codec = stream.get('codec_name', '')
    if codec != 'mjpeg':
        raise VideoError(
            f'{path}: codec is {codec!r}, expected mjpeg. Only Motion-JPEG recordings have one '
            'frame per packet, which is what the frame times are read from (the same restriction '
            'as drone_tracker\'s MVVideo).')
    width, height = int(stream.get('width', 0)), int(stream.get('height', 0))
    if width <= 0 or height <= 0:
        raise VideoError(f'{path}: invalid frame size {width}x{height}')
    num, den = (int(part) for part in stream['time_base'].split('/'))
    if num <= 0 or den <= 0:
        raise VideoError(f'{path}: invalid time base {stream["time_base"]}')

    listed = _run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts',
         '-of', 'csv=p=0', path]).split()
    try:
        pts = [int(value) for value in listed]
    except ValueError as error:
        raise VideoError(f'{path}: a video packet has no pts ({error})') from error
    if not pts:
        raise VideoError(f'{path}: no video frames')
    if any(later <= earlier for earlier, later in zip(pts, pts[1:])):
        raise VideoError(f'{path}: video packet timestamps are not strictly increasing')

    artist = document.get('format', {}).get('tags', {}).get('artist')
    start_time_us = None
    if artist is not None:
        try:
            start_time_us = int(str(artist).strip())
        except ValueError:
            if require_start:
                raise VideoError(
                    f'{path}: container tag artist={artist!r} is not the first frame time in '
                    'microseconds') from None
    offset = start_time_us if start_time_us is not None else 0
    times_us = [offset + _rescale_microseconds(p, num, den) for p in pts]
    return VideoInfo(path, codec, width, height, start_time_us, times_us, (num, den))


def _passthrough_flags(ffmpeg_major):
    """-fps_mode arrived in ffmpeg 5.1 (asked for from 6 on); older versions spell it -vsync 0.
    Without it the raw output is resampled to a constant rate and frames of a variable-rate
    recording get lost."""
    return ['-fps_mode', 'passthrough'] if ffmpeg_major >= 6 else ['-vsync', '0']


class VideoReader:
    """Decodes the luma plane of a recording, one frame per read(), in order.

    Frames come from an ffmpeg child process writing raw video to a pipe, so the decoding runs
    in another process. Frames may be skipped: their bytes are drained without being returned.
    With start_index the decoder is seek to just before that frame instead of starting from the
    first (Motion-JPEG has only key frames, so seeking is exact to the frame); next_index starts
    there and the frames before it cannot be read.
    """

    def __init__(self, info, passthrough_flags=None, start_index=0):
        self.info = info
        self._start_index = int(start_index)
        if not 0 <= self._start_index < info.frame_count:
            raise VideoError(f'{info.path}: frame {start_index} is outside the '
                             f'{info.frame_count} frames of the recording')
        self._scratch = np.empty((info.height, info.width), dtype=np.uint8)
        self._next_index = self._start_index
        #: True once the stream was read to its end (every later read returns None)
        self._ended = False
        self._stderr = tempfile.TemporaryFile()
        if passthrough_flags is None:
            passthrough_flags = _passthrough_flags(_ffmpeg_major())
        seek = []
        if self._start_index > 0:
            # Between the frame before and the first one wanted: the first frame out is the
            # one wanted whichever side of an exact match this ffmpeg starts. Relative to the
            # recording's first frame, which is where the container's own times start.
            before = info.times_us[self._start_index - 1]
            wanted = info.times_us[self._start_index]
            seek = ['-ss', '%.6f' % ((before + (wanted - before) / 2.0 - info.times_us[0]) * 1e-6)]
        command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', *seek, '-i', info.path,
                   '-map', '0:v:0', *passthrough_flags, '-f', 'rawvideo', '-pix_fmt', 'gray',
                   'pipe:1']
        self._process = None
        try:
            # its own session: a Ctrl-C in the terminal reaches the node, not the decoder
            self._process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=self._stderr, bufsize=0, start_new_session=True)
        except OSError as error:
            self._stderr.close()
            raise VideoError(f'cannot start ffmpeg: {error}') from error

    @property
    def next_index(self):
        """index of the first frame not read yet."""
        return self._next_index

    def _read_into(self, target):
        """Fill target from the pipe. Returns False at a clean end of stream."""
        view = memoryview(target).cast('B')
        filled = 0
        while filled < len(view):
            count = self._process.stdout.readinto(view[filled:])
            if not count:
                if filled:
                    self._ended = True
                    self.close()
                    raise VideoError(
                        f'{self.info.path}: the decoder stopped in the middle of frame '
                        f'{self._next_index}')
                return False
            filled += count
        return True

    def read(self, index):
        """Return frame `index` as a (height, width) uint8 array, or None past the last frame.

        Indices must not decrease: frames between the previous read and `index` are skipped.
        Reading up to the last listed frame checks that the stream really ends there.
        """
        if self._ended:
            return None
        if index < self._next_index:
            raise VideoError(f'frame {index} was already passed (next is {self._next_index})')
        while self._next_index < index:
            if not self._read_into(self._scratch):
                self._verify_end()
                return None
            self._next_index += 1
        frame = np.empty((self.info.height, self.info.width), dtype=np.uint8)
        if not self._read_into(frame):
            self._verify_end()
            return None
        self._next_index += 1
        if self._next_index == self.info.frame_count and self._read_into(self._scratch):
            self._ended = True
            self.close()
            raise VideoError(
                f'{self.info.path}: the decoder produced more than the {self.info.frame_count} '
                'frames the container lists')
        return frame

    def _verify_end(self):
        """The stream is over: the decoder must have produced exactly the listed frames."""
        decoded, listed = self._next_index - self._start_index, self.info.frame_count - self._start_index
        self._ended = True
        message = self._last_stderr()          # close() closes the file this is read from
        status = self.close()
        if status != 0:
            raise VideoError(
                f'{self.info.path}: ffmpeg exited with status {status}: {message}')
        if decoded != listed:
            raise VideoError(
                f'{self.info.path}: decoded {decoded} frames, the container lists {listed}')

    def _last_stderr(self):
        self._stderr.seek(0)
        return self._stderr.read().decode(errors='replace').strip()[-500:]

    def close(self):
        """Stop the decoder. Returns its exit status (0 when it finished its work)."""
        process, self._process = self._process, None
        if process is None:
            return 0
        status = None
        try:
            if process.stdout:
                process.stdout.close()
            try:
                status = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                status = process.wait()
        finally:
            self._stderr.close()
        return status if status is not None else 1

    def __del__(self):
        if getattr(self, '_process', None) is not None:
            self.close()


def _ffmpeg_major():
    for token in _run(['ffmpeg', '-version']).split()[2].split('.'):
        if token.isdigit():
            return int(token)
    return 0


class ReplayClock:
    """Maps wall time onto the recorded time axis: recorded = start + (wall - t0) * rate."""

    def __init__(self, start_time, rate=1.0, wall=time.perf_counter):
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError('replay rate must be positive')
        if not np.isfinite(start_time):
            raise ValueError('replay start time must be finite')
        self.rate = float(rate)
        self.start_time = float(start_time)
        self._wall = wall
        self._t0 = wall()

    def now(self):
        """recorded time that corresponds to this moment."""
        return self.start_time + (self._wall() - self._t0) * self.rate

    def seconds_until(self, recorded_time):
        """wall seconds until `recorded_time` is reached (0 once it has passed)."""
        return max(0.0, (recorded_time - self.now()) / self.rate)


class PacedFrames:
    """Hands out the frames of a recording at the pace they were captured.

    next_frame() blocks until a frame's capture time has come up on the replay clock, then
    returns the newest frame whose time has passed: like polling a free-running camera, frames
    that came and went while the caller was busy are not delivered (they are counted as
    skipped) and the caller never falls behind the recording.

    With a stride above one only every stride-th frame is handed out (frames in between are
    not counted as skipped): a 60 fps recording at stride 2 reaches the tracker the way a 30
    fps camera would, which is the rate its frame-counted settings were tuned at.
    """

    #: longest single wait, so a stop request is noticed even through a gap in the recording
    MAX_SLEEP = 0.05

    @staticmethod
    def bounds(times, start_time=None, end_time=None):
        """(first frame, end) of the time window on a list of ascending frame times: the frames
        with start_time <= time <= end_time. Raises ValueError when there is none."""
        first = bisect.bisect_left(times, start_time) if start_time is not None else 0
        last = bisect.bisect_right(times, end_time) if end_time is not None else len(times)
        if first >= last:
            raise ValueError('no frame in the requested time window')
        return first, last

    def __init__(self, reader, times_us, clock, start_time=None, end_time=None, stop_event=None,
                 stride=1):
        if int(stride) != stride or stride < 1:
            raise ValueError('stride must be a whole number of frames, at least 1')
        self.reader = reader
        self.clock = clock
        self.stop_event = stop_event
        self.stride = int(stride)
        self.times = [value * 1e-6 for value in times_us]
        first, last = self.bounds(self.times, start_time, end_time)
        self._first, self._end = first, last
        #: the frames that may be delivered, by index
        self._delivery = list(range(first, last, self.stride))
        self._delivery_times = [self.times[index] for index in self._delivery]
        self.returned = 0
        #: frames that were due to be delivered but went by while the caller was busy
        self.skipped = 0
        #: True once next_frame() has returned None: the window is over or the reader stopped.
        self.finished = False

    @property
    def window(self):
        """(first frame time, last frame time) of the replay window, recorded seconds."""
        return self._delivery_times[0], self._delivery_times[-1]

    @property
    def frame_count(self):
        """number of frames of the recording that fall in the window (before the stride)."""
        return self._end - self._first

    @property
    def first_frame(self):
        """index of the first frame of the window: where a decoder meant for it may start."""
        return self._first

    def prime(self):
        """Bring the decoder up to the window's first frame now: every frame before it is
        decoded and dropped. Call it while no frame is due yet - a decoder that starts from the
        first frame needs about 3 ms per frame it has to pass."""
        if self._first > self.reader.next_index:
            self.reader.read(self._first - 1)

    def count_due(self, recorded_time):
        """How many deliverable frames have their capture time at or before `recorded_time`."""
        return bisect.bisect_right(self._delivery_times, recorded_time)

    @property
    def delivery_count(self):
        """number of frames that may be delivered."""
        return len(self._delivery)

    def _stopped(self):
        return self.stop_event is not None and self.stop_event.is_set()

    def next_frame(self):
        """(luma frame, capture time in seconds, frame index), or None when over/stopped."""
        while True:
            if self._stopped():
                self.finished = True
                return None
            count = len(self._delivery)
            # the first frame that may still be delivered (frames before the window are not replayed)
            pending = bisect.bisect_left(self._delivery, max(self.reader.next_index, self._delivery[0]))
            if pending >= count:
                self.finished = True
                return None
            # the newest deliverable frame whose capture time has passed
            newest = bisect.bisect_right(self._delivery_times, self.clock.now(), pending, count) - 1
            if newest < pending:
                time.sleep(min(self.clock.seconds_until(self._delivery_times[pending]), self.MAX_SLEEP))
                continue
            self.skipped += newest - pending
            target = self._delivery[newest]
            frame = self.reader.read(target)
            if frame is None:
                self.finished = True
                return None
            self.returned += 1
            return frame, self.times[target], target
