#!/usr/bin/env python3
"""What a replay did, next to what the on-board tracker published on the same frames.

    tools/replay_report.py --trace <run>/trace.jsonl [--bag <bag directory>] [--video] [--lang zh]

Reads the trace of a replay (replay_launch.py leaves one next to the recorded bag), the on-board
/fpv/target_bbox of the bag the replay used, and writes into the trace's directory:

    metrics.json    everything below, as numbers
    metrics.md      the same as tables (printed too)
    timeline.png    three panels on one time axis: which tracker has a box, box width, the
                    distance between the two boxes
    review.mp4      (--video) every frame of the recording with both trackers' boxes: the whole
                    frame and a zoom on the target, at the recording's own pace. Blue: the
                    on-board tracker's box; thick orange: the box the replay publishes (after
                    its Kalman filter, what the interceptor gets); dashed teal: the replay's
                    tracker box before that filter (it mostly lies under the orange one). Every
                    box is drawn on its exact extent.

Frames are matched on capture time: the on-board boxes carry it in header.stamp, the replay's
trace and published boxes carry it to the microsecond. The on-board bag needs ROS 2 to decode
(source /opt/ros/jazzy/setup.bash).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from airsim_tracker.video_source import VideoReader, probe_video  # noqa: E402

#: categorical slots 1 and 2 of a validated palette, as BGR: on-board tracker, replay
#: categorical slots 1-3 of a validated palette, as BGR: the on-board tracker's box, the box
#: the replay publishes (after its Kalman filter), the replay's tracker box before that filter
ON_BOARD, PUBLISHED, TRACKER = (224, 125, 37), (48, 114, 244), (148, 184, 0)   # #257de0 #f47230 #00b894
INK, MUTED = (25, 25, 25), (102, 102, 102)
TEXT = {
    'en': dict(band='Which tracker has a target box, per frame of the recording',
               on_board='on-board tracker', replay='replay', no_box='no box', mission='MISSION',
               width='Width of the published box', width_y='box width (px, log scale)',
               distance='Distance between the replay\'s box and the on-board tracker\'s box',
               distance_y='centre distance (px)', time='seconds since the first frame of the recording',
               median='median', font='DejaVu Sans',
               line1='on-board tracker, blue: ', line2='replay, published box (thick orange): ',
               line3='replay, tracker box before the filter (dashed teal): ',
               legend='blue = on-board tracker    thick orange = box the replay publishes '
                      '(Kalman-filtered)    dashed teal = raw tracker box (mostly under the orange)',
               raw_box='%.0f x %.0f px', no_raw_box='none', no_target='no target',
               not_processed='not processed', box='box %.0f x %.0f px at (%.0f, %.0f)',
               published='%s, %.0f x %.0f px', from_board=', centre %.0f px from the on-board box',
               no_box_state='%s, no box', trigger='   MISSION trigger', zoom='   (right: zoom x%g)'),
    'zh': dict(band='录像逐帧：哪个跟踪器有目标框', on_board='板载跟踪器', replay='回放', no_box='无框',
               mission='MISSION', width='发布框的宽度', width_y='框宽（像素，对数轴）',
               distance='回放的框与板载框的中心距离', distance_y='中心距离（像素）',
               time='距录像第一帧的时间（秒）', median='中位数', font='SimHei',
               line1='板载跟踪器（蓝）：', line2='回放发布的框（粗橙）：',
               line3='回放跟踪器的原始框（青色虚线，滤波前）：',
               legend='蓝 = 板载跟踪器    粗橙 = 回放发布的框（卡尔曼滤波后，下游收到的）    '
                      '青色虚线 = 跟踪器的原始框（滤波前，与橙框几乎重合）',
               raw_box='%.0f x %.0f px', no_raw_box='无', no_target='无目标',
               not_processed='未处理', box='框 %.0f x %.0f px，位于 (%.0f, %.0f)',
               published='%s，%.0f x %.0f px', from_board='，距板载框中心 %.0f px',
               no_box_state='%s，无框', trigger='   MISSION 触发', zoom='   （右侧放大 x%g）',
               states={0: '检测中', 1: '发现目标', 2: '跟踪中', 3: '丢失'}),
}
STATES = {0: 'detecting', 1: 'target found', 2: 'tracking', 3: 'lost'}


def published(frame):
    """The box the replay published for that frame, as (x, y, w, h); None when it published none."""
    if not frame or not frame.get('published') or not frame.get('bbox'):
        return None
    return tuple(frame['bbox'])


def centre(box):
    x, y, w, h = box
    return np.array([x + w / 2.0, y + h / 2.0, w, h])


def reference_boxes(bag):
    """What the on-board tracker published on /fpv/target_bbox (needs ROS 2)."""
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
    from vision_msgs.msg import Detection2D

    from airsim_tracker.replay_support import resolve_bag
    uri, storage_id = resolve_bag(bag)
    reader = SequentialReader()
    reader.open(StorageOptions(uri=uri, storage_id=storage_id), ConverterOptions('cdr', 'cdr'))
    boxes = []
    while reader.has_next():
        name, data, _ = reader.read_next()
        if name != '/fpv/target_bbox':
            continue
        message = deserialize_message(data, Detection2D)
        stamp = message.header.stamp
        boxes.append({'t_us': stamp.sec * 1_000_000 + stamp.nanosec // 1000,
                      'box': ((message.bbox.center.position.x - message.bbox.size_x / 2,
                               message.bbox.center.position.y - message.bbox.size_y / 2,
                               message.bbox.size_x, message.bbox.size_y)
                              if message.header.frame_id else None)})
    reader.close()
    return boxes


def load(trace_path, bag=None):
    """The replay's trace, with the on-board box and the replay's record of every video frame."""
    header, frames, yolo, summary = None, [], [], None
    with open(trace_path) as stream:
        for line in stream:
            record = json.loads(line)
            if record.get('type') == 'header':
                header = record
            elif record.get('type') == 'frame':
                frames.append(record)
            elif record.get('type') == 'yolo':
                yolo.append(record)
            elif record.get('type') == 'summary':
                summary = record
    if header is None:
        raise SystemExit(f'{trace_path} has no header record: not a replay trace')
    video = probe_video(header['video'])
    times_us = video.times_us
    bag = bag or header.get('bag')
    boxes = []
    if not bag:
        print('note: the replay ran without a bag; nothing to set it against', file=sys.stderr)
    elif not os.path.exists(bag):
        print(f'WARNING: the bag of the replay is not there any more ({bag}): the on-board '
              'tracker\'s boxes cannot be read, and every replay box counts as "replay only"',
              file=sys.stderr)
    else:
        boxes = reference_boxes(bag)
        if not boxes:
            print(f'WARNING: {bag} has no /fpv/target_bbox (the on-board tracker\'s boxes): '
                  'nothing to set the replay against', file=sys.stderr)
    per_frame = [{'t_us': t, 'on_board': None, 'frame': None} for t in times_us]
    for item in boxes:                          # the on-board stamps are the frames' own
        index = int(np.searchsorted(times_us, item['t_us']))
        if index < len(times_us) and abs(times_us[index] - item['t_us']) < 2:
            per_frame[index]['on_board'] = item['box']
    for frame in frames:
        if frame.get('frame') is not None:
            per_frame[frame['frame']]['frame'] = frame
    mission = [item['t'] for item in header.get('triggers', []) if item['kind'] == 'MISSION']
    # the frames the replay was due to deliver: from the window's first frame, every stride-th
    stride = int(header.get('stride') or 1)
    schedule = header.get('schedule') or {}
    first = int(np.searchsorted(times_us, round(schedule.get('start_time', times_us[0] * 1e-6) * 1e6)))
    last = int(np.searchsorted(times_us, round(schedule.get('end_time', times_us[-1] * 1e-6) * 1e6), side='right'))
    deliverable = np.zeros(len(times_us), dtype=bool)
    deliverable[first:last:stride] = True
    return {'header': header, 'frames': frames, 'yolo': yolo, 'summary': summary, 'video': video,
            'per_frame': per_frame, 'start': times_us[0] * 1e-6, 'deliverable': deliverable,
            'mission': mission[0] if mission else None}


def spans(flags):
    """[(first index, last index)] of the runs where the flags are True."""
    runs, start = [], None
    for index, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index - 1))
            start = None
    return runs


def stats(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return {'n': int(values.size), 'median': float(np.median(values)),
            'p90': float(np.percentile(values, 90)), 'max': float(values.max())}


def series_of(run):
    """Per video frame: time, the on-board box, the replay's published box, the replay's record."""
    t0 = run['start']
    items = run['per_frame']
    on_board = [item['on_board'] for item in items]
    replay = [published(item['frame']) for item in items]
    return {'t': np.array([item['t_us'] * 1e-6 - t0 for item in items]),
            'on_board': on_board, 'replay': replay,
            'has_on_board': np.array([box is not None for box in on_board]),
            'has_replay': np.array([box is not None for box in replay]),
            'processed': np.array([item['frame'] is not None for item in items]),
            'deliverable': run['deliverable']}


def metrics(run, series):
    per, t = run['per_frame'], series['t']
    on_board, replay = series['on_board'], series['replay']
    theirs, mine = series['has_on_board'], series['has_replay']
    summary = run['summary'] or {}
    header = run['header']
    result = {
        'video': {'frames': len(per), 'duration_s': float(t[-1] - t[0]),
                  'width': run['video'].width, 'height': run['video'].height},
        'replay_run': {key: summary.get(key) for key in
                       ('processed', 'skipped', 'undelivered', 'detector_deaths', 'yolo_jobs',
                        'yolo_detections', 'warmup_ms', 'error')},
        'replay_parameters': {key: header['parameters'].get(key) for key in (
            'yolo_conf_threshold', 'yolo_nms_threshold', 'yolo_interval', 'iou_reset_threshold',
            'iou_calibrate_threshold', 'lost_max_count', 'max_position_jump',
            'position_jump_size_ratio', 'enable_dcf', 'replay.frame_stride', 'replay.rate', 'replay.lead')},
        'on_board_tracker': header.get('on_board_tracker'),
        'counts': {'both': int((theirs & mine).sum()), 'on_board_only': int((theirs & ~mine).sum()),
                   'replay_only': int((~theirs & mine).sum()), 'neither': int((~theirs & ~mine).sum()),
                   # due to be delivered but never were (the tracker was busy, or OFF came first)
                   'not_processed': int((series['deliverable'] & ~series['processed']).sum()),
                   # not due by design: other positions of a stride, or outside the replayed stretch
                   'not_due': int((~series['deliverable'] & ~series['processed']).sum())},
    }

    def presence(flags, delivered):
        """Where the flags hold, counted on the frames that matter: every frame for the on-board
        tracker, the frames the replay processed for the replay (with a stride above one or
        a skipped frame, the ones in between say nothing about it)."""
        axis = np.where(delivered)[0]
        runs = spans([flags[index] for index in axis])
        if not runs:
            return None
        frames = [int(axis[runs[0][0]]), int(axis[runs[-1][1]])]
        return {'first_frame': frames[0], 'first_t': float(t[frames[0]]),
                'last_frame': frames[1], 'last_t': float(t[frames[1]]),
                'segments': [[int(axis[a]), int(axis[b])] for a, b in runs]}

    result['on_board_box'] = presence(theirs, np.ones(len(t), dtype=bool))
    result['replay_box'] = presence(mine, series['processed'])
    if run['mission'] is not None:
        result['mission_t'] = run['mission'] - run['start']
        for who in ('on_board_box', 'replay_box'):
            if result[who]:
                result[who]['first_t_after_mission_s'] = result[who]['first_t'] - result['mission_t']

    pairs = [(centre(a), centre(b)) for a, b in zip(on_board, replay) if a is not None and b is not None]
    if pairs:
        a, b = (np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
        offset = b[:, :2] - a[:, :2]
        distance = np.hypot(offset[:, 0], offset[:, 1])
        result['agreement'] = {
            'frames': len(pairs), 'centre_distance_px': stats(distance),
            'centre_distance_in_target_widths': stats(distance / a[:, 2]),
            'dx_px': stats(offset[:, 0]), 'dy_px': stats(offset[:, 1]),
            'width_ratio_replay_over_on_board': stats(b[:, 2] / a[:, 2]),
            'lag_frames': lag(on_board, replay),
        }
    result['centre_step_px_per_frame'] = {
        name: stats(step(boxes, series)) for name, boxes in (('on_board', on_board), ('replay', replay))}
    result['centre_step_where_both_px_per_frame'] = {
        name: stats(step([box if both else None for box, both in zip(boxes, theirs & mine)], series))
        for name, boxes in (('on_board', on_board), ('replay', replay))}
    result['timing_ms'] = {
        'frame_processing': stats([f['proc_ms'] for f in run['frames']]),
        'read': stats([f['read_ms'] for f in run['frames']]),
        'yolo_latency': stats([j['latency_ms'] for j in run['yolo']]),
        'yolo_latency_roi': stats([j['latency_ms'] for j in run['yolo'] if j['roi']]),
        'yolo_latency_no_roi': stats([j['latency_ms'] for j in run['yolo'] if not j['roi']]),
    }
    result['slowest_frames'] = [
        {'frame': f['frame'], 'proc_ms': round(f['proc_ms'], 1), 'reanchored': f['reanchored']}
        for f in sorted(run['frames'], key=lambda frame: -frame['proc_ms'])[:3]]
    result['per_second'] = per_second(run, series)
    return result


def step(boxes, series):
    """Centre moves between consecutive frames that both have a box."""
    moves = []
    for previous, current, previous_t, current_t in zip(boxes, boxes[1:], series['t'], series['t'][1:]):
        if previous is not None and current is not None and 0 < current_t - previous_t < 0.05:
            moves.append(float(np.linalg.norm(centre(current)[:2] - centre(previous)[:2])))
    return moves


def lag(on_board, replay, reach=15):
    """(lag in frames, median error in px at that lag): how far the replay's centre track has to
    be moved back in time to lie best on the on-board's. Positive: the replay is behind."""
    indices = [i for i, (a, b) in enumerate(zip(on_board, replay)) if a is not None and b is not None]
    best = None
    for shift in range(-reach, reach + 1):
        error = [float(np.linalg.norm(centre(replay[indices[k]])[:2] - centre(on_board[indices[k - shift]])[:2]))
                 for k in range(len(indices))
                 if 0 <= k - shift < len(indices) and indices[k] - indices[k - shift] == shift]
        if len(error) > len(indices) * 0.6 and (best is None or np.median(error) < best[1]):
            best = (shift, float(np.median(error)))
    return best


def per_second(run, series):
    rows = []
    for second in range(int(np.floor(series['t'][-1])) + 1):
        where = [i for i, t in enumerate(series['t']) if second <= t < second + 1]
        offsets = [float(np.hypot(*(centre(series['replay'][i])[:2] - centre(series['on_board'][i])[:2])))
                   for i in where if series['on_board'][i] is not None and series['replay'][i] is not None]
        widths = [series['on_board'][i][2] for i in where if series['on_board'][i] is not None]
        rows.append({'second': second, 'frames': len(where),
                     'on_board_box': sum(series['has_on_board'][i] for i in where),
                     'replay_box': sum(series['has_replay'][i] for i in where),
                     'replay_processed': sum(series['processed'][i] for i in where),
                     'on_board_width_px': float(np.median(widths)) if widths else None,
                     'centre_distance_px': float(np.median(offsets)) if offsets else None})
    return rows


def markdown(result):
    counts = result['counts']
    lines = ['# Replay against the on-board tracker', '', '| | frames |', '|---|---|',
             f"| both have a box | {counts['both']} |",
             f"| only the on-board tracker has a box | {counts['on_board_only']} |",
             f"| only the replay has a box | {counts['replay_only']} |",
             f"| neither has a box | {counts['neither']} |",
             f"| due to the replay but not processed (skipped, or cut off) | {counts['not_processed']} |"]
    if counts.get('not_due'):
        lines.append(f"| not due to the replay by design (other stride positions, or outside the "
                     f"replayed stretch) | {counts['not_due']} |")
    lines.append('')
    for who, name in (('on_board_box', 'on-board tracker'), ('replay_box', 'replay')):
        info = result[who]
        if info:
            line = (f"- {name}: first box at t+{info['first_t']:.3f} s (frame {info['first_frame']}), last at "
                    f"t+{info['last_t']:.3f} s, {len(info['segments'])} stretch(es)")
            if 'first_t_after_mission_s' in info:
                line += f"; {info['first_t_after_mission_s']:+.3f} s against MISSION"
            lines.append(line)
    agreement = result.get('agreement')
    if agreement:
        distance = agreement['centre_distance_px']
        lines += ['', f"On the {agreement['frames']} frames where both have a box: the centres are "
                  f"{distance['median']:.1f} px apart (p90 {distance['p90']:.1f}, max {distance['max']:.1f}; "
                  f"{agreement['centre_distance_in_target_widths']['median']:.2f} target widths at the median), "
                  f"the replay's box is {agreement['width_ratio_replay_over_on_board']['median']:.2f}x as wide."]
    both = result['centre_step_where_both_px_per_frame']
    if both['on_board'] and both['replay']:
        lines.append(f"On those frames the centre moves per frame: on-board {both['on_board']['median']:.2f} px, "
                     f"replay {both['replay']['median']:.2f} px (medians).")
    lines += ['', '| timing (ms) | median | p90 | max |', '|---|---|---|---|']
    for name, values in result['timing_ms'].items():
        if values:
            lines.append(f"| {name} | {values['median']:.1f} | {values['p90']:.1f} | {values['max']:.1f} |")
    lines += ['', '| t | frames | on-board box | replay box | replay processed | on-board width px | '
              'centre distance px (median) |', '|---|---|---|---|---|---|---|']
    for row in result['per_second']:
        lines.append(f"| t+{row['second']} s | {row['frames']} | {row['on_board_box']} | {row['replay_box']} | "
                     f"{row['replay_processed']} | "
                     f"{'' if row['on_board_width_px'] is None else '%.1f' % row['on_board_width_px']} | "
                     f"{'' if row['centre_distance_px'] is None else '%.1f' % row['centre_distance_px']} |")
    return '\n'.join(lines) + '\n'


def plot_timeline(series, path, title, lang='en'):
    """Three panels on one time axis: who has a box, box width, distance between the boxes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    text = TEXT[lang if lang in TEXT else 'en']
    blue, orange = '#257de0', '#f47230'
    plt.rcParams.update({'font.family': text['font'], 'font.size': 10, 'axes.unicode_minus': False,
                         'axes.edgecolor': '#cccccc', 'axes.labelcolor': '#191919',
                         'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.titlecolor': '#191919',
                         'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'figure.facecolor': 'white'})
    figure, axes = plt.subplots(3, 1, figsize=(13, 8.2), sharex=True,
                                gridspec_kw={'height_ratios': [1.0, 1.5, 1.3], 'hspace': 0.34})
    t = series['t']
    end = t[-1] + (t[-1] - t[0]) * 0.16 + 0.2
    mission = series.get('mission_t')

    axis = axes[0]                                   # 1. state bands
    for row, flags, color, name in ((1, series['has_on_board'], blue, text['on_board']),
                                    (0, series['has_replay'], orange, text['replay'])):
        axis.fill_between(t, row + 0.2, row + 0.8, where=flags, step='mid', color=color, linewidth=0)
        axis.annotate(name, xy=(0, row + 0.5), xycoords=('axes fraction', 'data'), xytext=(-10, 0),
                      textcoords='offset points', va='center', ha='right', fontsize=10, color='#191919',
                      annotation_clip=False)
        for start, last in spans(flags):
            if t[last] - t[start] >= 0.4:
                axis.text((t[start] + t[last]) / 2, row + 0.5, f'{t[last] - t[start]:.2f} s',
                          ha='center', va='center', color='white', fontsize=9)
        for start, last in spans(~flags):
            if t[last] - t[start] >= 1.5:
                axis.text((t[start] + t[last]) / 2, row + 0.5, text['no_box'],
                          ha='center', va='center', color='#666666', fontsize=9)
    axis.set_ylim(-0.1, 2.3)
    axis.set_yticks([])
    axis.set_title(text['band'], pad=6)
    for name in ('top', 'right', 'left'):
        axis.spines[name].set_visible(False)

    axis = axes[1]                                   # 2. box width
    for boxes, color, name in ((series['on_board'], blue, text['on_board']),
                               (series['replay'], orange, text['replay'])):
        rows = [(time, centre(box)[2]) for time, box in zip(t, boxes) if box is not None]
        if not rows:
            continue
        axis.plot([r[0] for r in rows], [r[1] for r in rows], color=color, linewidth=2, label=name)
        axis.annotate(f'{name} {rows[-1][1]:.0f} px', (rows[-1][0], rows[-1][1]), xytext=(6, 0),
                      textcoords='offset points', va='center', fontsize=9, color='#191919')
    axis.set_yscale('log')
    axis.set_yticks([10, 20, 50, 100, 200])
    axis.set_yticklabels(['10', '20', '50', '100', '200'])
    axis.set_ylabel(text['width_y'], fontsize=9)
    axis.set_title(text['width'], pad=8)
    axis.legend(loc='upper left', frameon=False, fontsize=9)

    axis = axes[2]                                   # 3. distance between the two boxes
    rows = [(time, float(np.hypot(*(centre(b)[:2] - centre(a)[:2]))))
            for time, a, b in zip(t, series['on_board'], series['replay']) if a is not None and b is not None]
    if rows:
        values = np.array([r[1] for r in rows])
        axis.plot([r[0] for r in rows], [r[1] for r in rows], color='#191919', linewidth=2)
        axis.axhline(float(np.median(values)), color=orange, linewidth=1.5, linestyle=(0, (5, 4)))
        axis.annotate(f"{text['median']} {np.median(values):.1f} px", (t[0], float(np.median(values))),
                      xytext=(4, -11), textcoords='offset points', fontsize=9, color='#191919')
    axis.set_ylabel(text['distance_y'], fontsize=9)
    axis.set_xlabel(text['time'], fontsize=9)
    axis.set_title(text['distance'], pad=8)

    for axis in axes:
        if mission is not None:
            axis.axvline(mission, color='#999999', linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        if axis is not axes[0]:
            axis.grid(axis='y', color='#eeeeee', linewidth=0.8)
        axis.set_xlim(t[0], end)
    if mission is not None:
        axes[0].text(mission, 2.12, text['mission'], ha='center', va='bottom', fontsize=9, color='#666666')
    figure.suptitle(title, x=0.125, ha='left', fontsize=12, fontweight='bold')
    figure.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(figure)


def review_video(run, series, path, work_dir, lang='en'):
    """Every frame of the recording with both trackers' boxes, at the recording's own pace."""
    text = TEXT[lang if lang in TEXT else 'en']
    video = run['video']
    reader = VideoReader(video)
    frames_dir = os.path.join(work_dir, 'frames')
    os.makedirs(frames_dir, exist_ok=True)
    listing = []
    panel = (960, 600)
    scale_full = panel[0] / video.width
    count = len(run['per_frame'])
    mission_t, t0 = series.get('mission_t'), run['start']

    def corners(box, origin, scale):
        x, y, w, h = box
        return ((int(round(x * scale - origin[0])), int(round(y * scale - origin[1]))),
                (int(round((x + w) * scale - origin[0])), int(round((y + h) * scale - origin[1]))))

    def draw(canvas, box, origin, scale, color, thickness):
        """A box on its exact extent. No margin, on none of them: the boxes must be
        comparable by eye (a margin of a dozen pixels made a 23 px box look twice its size)."""
        p1, p2 = corners(box, origin, scale)
        cv2.rectangle(canvas, p1, p2, color, thickness)

    def draw_dashed(canvas, box, origin, scale, color, thickness, dash=9, gap=6):
        """A dashed box, for the one that mostly lies under another."""
        (x1, y1), (x2, y2) = corners(box, origin, scale)
        for ax, ay, bx, by in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
            length = max(abs(bx - ax), abs(by - ay))
            position = 0
            while position < length:
                end = min(position + dash, length)
                cv2.line(canvas, (round(ax + (bx - ax) * position / length), round(ay + (by - ay) * position / length)),
                         (round(ax + (bx - ax) * end / length), round(ay + (by - ay) * end / length)),
                         color, thickness)
                position = end + gap

    try:
        for index, item in enumerate(run['per_frame']):
            frame = reader.read(index)
            if frame is None:
                break
            image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            their, record = item['on_board'], item['frame']
            mine = published(record)
            tracker = tuple(record['tracker_box']) if record and record.get('tracker_box') else None
            boxes = [box for box in (their, mine, tracker) if box is not None]
            if boxes:
                cx = float(np.median([box[0] + box[2] / 2 for box in boxes]))
                cy = float(np.median([box[1] + box[3] / 2 for box in boxes]))
                size = max(max(box[2], box[3]) for box in boxes)
            else:
                cx, cy, size = video.width / 2.0, video.height / 2.0, 0.0
            zoom = 2.0 if size < 120 else 1.0
            full = cv2.resize(image, panel, interpolation=cv2.INTER_AREA)
            window = (int(round(panel[0] / zoom)), int(round(panel[1] / zoom)))
            x0, y0 = int(round(max(0, min(cx - window[0] / 2.0, video.width - window[0])))), \
                int(round(max(0, min(cy - window[1] / 2.0, video.height - window[1]))))
            piece = image[y0:y0 + window[1], x0:x0 + window[0]]
            if piece.shape[:2] != (window[1], window[0]):     # a recording smaller than the window
                piece = cv2.copyMakeBorder(piece, 0, window[1] - piece.shape[0], 0, window[0] - piece.shape[1],
                                           cv2.BORDER_CONSTANT, value=(0, 0, 0))
            crop = cv2.resize(piece, panel,
                              interpolation=cv2.INTER_NEAREST if zoom > 1 else cv2.INTER_AREA)
            for canvas, origin, scale in ((full, (0.0, 0.0), scale_full),
                                          (crop, (x0 * zoom, y0 * zoom), zoom)):
                if their:
                    draw(canvas, their, origin, scale, ON_BOARD, 2)
                if mine:
                    draw(canvas, mine, origin, scale, PUBLISHED, 4)
                if tracker:
                    # on top: where the two replay boxes coincide the edge alternates teal and orange
                    draw_dashed(canvas, tracker, origin, scale, TRACKER, 2)
            distance = (float(np.hypot(centre(mine)[0] - centre(their)[0], centre(mine)[1] - centre(their)[1]))
                        if their and mine else None)
            time = item['t_us'] * 1e-6 - t0
            at_mission = mission_t is not None and abs(time - mission_t) < 0.009
            lines = [
                'frame %d   t+%.3f s%s%s' % (index, time, text['trigger'] if at_mission else '',
                                             text['zoom'] % zoom),
                text['line1'] + (text['box'] % (their[2], their[3], their[0] + their[2] / 2, their[1] + their[3] / 2)
                                 if their else text['no_target']),
                text['line2'] + (
                    text['not_processed'] if record is None else
                    (text['published'] % (text.get('states', STATES).get(record['state'], '?'), mine[2], mine[3])
                     + (text['from_board'] % distance if distance is not None else '')) if mine else
                    text['no_box_state'] % text.get('states', STATES).get(record['state'], '?')),
                text['line3'] + (text['raw_box'] % (tracker[2], tracker[3]) if tracker else text['no_raw_box']),
                text['legend'],
            ]
            name = os.path.join(frames_dir, '%06d.jpg' % index)
            cv2.imwrite(name, label_bar(np.hstack([full, crop]), lines, lang=lang),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            # shown until the next frame was captured: the recording's own pace
            later = video.times_us[index + 1] if index + 1 < count else item['t_us'] + 16667
            listing.append("file '%s'\nduration %.6f\n" % (name, (later - item['t_us']) * 1e-6))
    finally:
        reader.close()
    if not listing:
        raise SystemExit('the video has no frames')
    list_path = os.path.join(work_dir, 'frames.txt')
    with open(list_path, 'w') as stream:
        stream.write(''.join(listing))
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                    '-i', list_path, '-fps_mode', 'passthrough', '-c:v', 'libx264', '-preset', 'medium',
                    '-crf', '18', '-pix_fmt', 'yuv420p', '-video_track_timescale', '60000',
                    '-movflags', '+faststart', path], check=True)
    return len(listing)


_FONTS = {}


def _font(lang, size):
    """OpenCV's built-in font has no Chinese; PIL with a font that has (Noto Sans CJK, SimHei)."""
    from PIL import ImageFont
    if lang not in _FONTS:
        _FONTS[lang] = None
        for family in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'SimHei', 'WenQuanYi Zen Hei'):
            match = subprocess.run(['fc-match', '-f', '%{family}\t%{file}', family],
                                   capture_output=True, text=True).stdout
            found = match.split('\t', 1)
            if len(found) == 2 and found[0].lower().startswith(family.lower()) and os.path.isfile(found[1]):
                _FONTS[lang] = found[1]
                break
    return ImageFont.truetype(_FONTS[lang], size) if _FONTS[lang] else None


def label_bar(image, lines, height=28, lang='en'):
    """The text bar above a frame of the review video."""
    if lang != 'en' and _font(lang, 20) is not None:
        from PIL import Image, ImageDraw
        bar = Image.new('RGB', (image.shape[1], height * len(lines)), (0, 0, 0))
        draw = ImageDraw.Draw(bar)
        for index, line in enumerate(lines):
            draw.text((8, height * index + 3), line, fill=(255, 255, 255), font=_font(lang, 20))
        return np.vstack([np.asarray(bar)[:, :, ::-1], image])
    bar = np.zeros((height * len(lines), image.shape[1], 3), np.uint8)
    for index, line in enumerate(lines):
        cv2.putText(bar, line, (8, height * index + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255),
                    1, cv2.LINE_AA)
    return np.vstack([bar, image])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trace', required=True, help='trace.jsonl of a replay')
    parser.add_argument('--bag', help='the on-board bag (default: the one the replay used)')
    parser.add_argument('--video', action='store_true', help='also write review.mp4 (takes a while)')
    parser.add_argument('--out', help='output directory (default: the trace\'s)')
    parser.add_argument('--lang', default='en', choices=sorted(TEXT))
    parser.add_argument('--title', default='Replay of a recording')
    arguments = parser.parse_args(argv)
    out = arguments.out or os.path.dirname(os.path.abspath(arguments.trace))
    os.makedirs(out, exist_ok=True)
    run = load(arguments.trace, arguments.bag)
    series = series_of(run)
    if run['mission'] is not None:
        series['mission_t'] = run['mission'] - run['start']
    result = metrics(run, series)
    with open(os.path.join(out, 'metrics.json'), 'w') as stream:
        json.dump(result, stream, indent=1, default=float)
    with open(os.path.join(out, 'metrics.md'), 'w') as stream:
        stream.write(markdown(result))
    plot_timeline(series, os.path.join(out, 'timeline.png'), arguments.title, arguments.lang)
    print(markdown(result))
    if arguments.video:
        with tempfile.TemporaryDirectory(prefix='replay_review_') as work:
            count = review_video(run, series, os.path.join(out, 'review.mp4'), work, arguments.lang)
        print('review.mp4: %d frames' % count)
    return 0


if __name__ == '__main__':
    sys.exit(main())
