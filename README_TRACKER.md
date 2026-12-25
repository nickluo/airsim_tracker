# AirSim Tracker

ROS 2 (`ament_python`, Jazzy) package that tracks one target in Cosys-AirSim for the
`drone_interceptor` stack: a TensorRT YOLO engine detects the target, NanoTrack fused
with a grayscale DCF follows it frame to frame, and a Kalman filter smooths the box.
This file covers the interfaces, how to run the node and its parameters as of
2026-12-25 (replaying recordings added); `CLAUDE.md` has the internals.

## Bridge and LOS integration

Camera/gimbal control is now owned by `apm_bridge::CustomLinkVehicleNode`, for
both XFrobot hardware and AirSim. Tracker no longer starts `gimbal_control_loop`
or publishes `/fpv/gimbal`; it subscribes to bridge camera feedback and uses the
camera orientation returned with each image for capture-time compensation.
`enable_gimbal` remains an accepted but inactive compatibility argument:
configure `airsim.gimbal_enabled`, `gimbal.model`, `gimbal.pitch_aim` and `gimbal.pitch_hold` in the
bridge. Set the controlled AirSim camera's `Gimbal.Stabilization` to **0.0**
and restart Play to avoid two competing camera controllers. Add
`"ServoTimeConstant": 0.02` to the same `Gimbal` block for the simulator's
gimbal plant (the camera holds the world orientation of each command through a
20 ms servo instead of riding rigidly with the airframe, 2026-11-27).

Bridge AIM requests body-relative pitch `-90 + pitch_aim` (ROS FLU, up = -90 deg;
the boresight is `90 - pitch_aim` degrees above the nose, whatever the camera
mount), within mechanical limits. MISSION centers target LOS at zero and does not
add `pitch_hold`; HORIZON uses `pitch_hold` relative to horizontal. A requested
AIM line beyond the pitch travel is clamped with a warning rather than silently
enlarging real hardware travel.

Every `/fpv/target_bbox` publication has a paired `/fpv/target_los`
(`geometry_msgs/msg/TwistStamped`) with the same timestamp:

- `header.frame_id="camera_flu"` means valid; empty means target lost or invalid.
- `twist.linear.y/z`: LOS pitch/yaw in **rad**, down-positive / left-positive.
- `twist.angular.y/z`: pitch/yaw angle derivatives in **rad/s**, with camera
  and airframe rotational ego-motion removed. The x fields are unused.
- First/gap/reinitialized observations start with zero rate. Loss resets history.
- No camera pose is published with the boxes, as on the real tracker: the interceptor
  de-rotates every box with the `/fpv/gimbal` stream at the box's stamp. (Until
  2026-11-30 this tracker added the image's true capture pose on
  `/fpv/bbox_camera_pose`, for the simulator's camera drag, which was fixed at the
  root on 2026-11-27. The capture pose is a path the vehicle never takes, so it was
  removed; on the collision-free pass the two paths do not differ, within 0.02 m.)
- `los.rate_filter_tau` defaults to **0.12 s**. The previous ray and filtered
  tangent rate are transformed into the current camera frame before filtering.
- **Not in the control chain since 2026-11-30**: `apm_bridge` derives the gimbal's
  target LOS from `/fpv/target_bbox` itself, the way the real tracker does (the box,
  read with the `/fpv/gimbal` sample nearest to its stamp;
  `apm_bridge/include/target_los.h`), and no longer subscribes to
  `/fpv/target_los`. What the bridge cannot see in a box is a re-anchor: so the first
  box published after the tracker was pulled back by YOLO (`kf_needs_reset`) carries
  `Detection2D.id = "reanchored"` (every other box leaves `id` empty), and the bridge
  restarts its rate filter for it, as this node does for its own LOS. This tracker's own LOS is computed from the image's true
  capture pose, which the vehicle tracker never has. What still reads the topic:
  the acceptance mission script (`airsim_intercept_mission.py`: visual-target
  calibration and the trajectory log).
- No range is available: translation is intentionally retained as relative
  target LOS motion, not falsely treated as fully compensated target velocity.

The bbox is the Kalman filter's floating-point box. By default
(`publish_prediction`, a launch argument, `False`) both topics are stamped with
the image's **capture time**: the box is the filter state at that instant and the
LOS is computed with the capture-time camera orientation. With
`publish_prediction:=True` the box is instead projected to the newest
`/fpv/gimbal` pose (pixel-velocity extrapolation, rotated into that camera
frame) and the header reports that **projection time**. That shortens the
latency but cannot remove it: the newest pose is never the publish time. In that
mode, without a fresh pose (not older than the capture, at most 0.3 s old) a
warning is emitted and both topics use the synchronized capture-time
pose/timestamp. The debug image always retains its capture timestamp.

Neither consumer relies on the projection. `apm_bridge` and `drone_interceptor`
read every box as a measurement at its own stamp and take the `/fpv/gimbal` pose
for that stamp; the interceptor then compensates the remaining latency itself
(its estimator steps to the measurement epoch, and the state is carried on to
the control time).

Tracker accepts `airsim.host`, `airsim.port`, `airsim.vehicle_name` and
`airsim.camera_name`; match them to bridge settings (defaults 127.0.0.1:41451,
Copter, camera 0). Neither camera orientation caching nor LOS estimation makes
extra blocking AirSim calls on the ROS callback thread.
The synthetic `airsim_emu_tracker_node` also pairs its bbox publications with
the same LOS contract, so bridge MISSION works with either tracker.

## Running

```bash
cd /media/nick/data/workspace/fpv_ws
colcon build --packages-select airsim_tracker --symlink-install && source install/setup.bash
ros2 launch airsim_tracker launch.py                      # detector + tracker + KF; preview image from start
ros2 launch airsim_tracker launch.py profile:=true        # + one [prof Nf] timing line every 60 frames
ros2 launch airsim_tracker launch.py enable_dcf:=false    # pure NanoTrack center (A/B the DCF fusion)
ros2 launch airsim_tracker emu_launch.py                  # synthetic boxes from ground truth, no detector
ros2 launch airsim_tracker radar_launch.py                # simulated relay radar, a separate node
```

- Detection and tracking start and stop on `/fpv/tracker_trigger` (`std_msgs/Header`,
  `frame_id` `ON` / `OFF`). Before the first ON the node only publishes the preview image.
- The gimbal is not started here: `apm_bridge::CustomLinkVehicleNode` controls it and
  publishes `/fpv/gimbal`, which this node subscribes to.
- The acceptance mission script (`betaflight/src/test/sitl/airsim_intercept_mission.py`)
  starts the whole stack itself, the tracker as
  `ros2 launch airsim_tracker launch.py show_video:=True publish_prediction:=False`.
- `emu_launch.py` takes no arguments. The emu node needs `apm_bridge` running (it reads
  `/fpv/odom`) and a display (`cv2.imshow`); unlike the main node it is not gated by the
  trigger and stamps its boxes with the publish time (50 Hz timer), not the capture time.
- Running the executable directly (`ros2 run airsim_tracker airsim_tracker_node`) needs
  the three engine paths, and runs on the node defaults rather than `launch.py`'s (see
  the table below).

## Pipeline

1. **Images.** `simGetImages` on the `process()` thread, paced to `capture_rate`;
   grayscale, expanded to 3 channels. Each response carries the camera orientation at
   capture time.
2. **Detection.** A TensorRT YOLO engine runs on its own thread: ROI crop around the
   predicted or tracked box → full image → overlapping tiles, stopping at the first stage
   that finds the target. It is offered every frame while the tracker is uninitialized
   (whenever the worker is idle) and every `yolo_interval` frames while tracking.
3. **Tracking.** NanoTrack gives the box and its scale each frame; the grayscale DCF locks
   a low-jitter center. Output = DCF center + NanoTrack size.
4. **Kalman filter.** 6-state filter in pixel/camera-ray space with camera-rotation
   compensation. The published box is its `predict_only` box, not the raw tracker box.
5. **Outputs.** `/fpv/target_bbox` + `/fpv/target_los` every frame (empty `frame_id` when
   lost), `/fpv/tracker_state` and a MAVLink status text on every state change.

How detections and tracker boxes are accepted:

- A YOLO box is compared with the tracker box of the *same* frame by IoU: below
  `iou_reset_threshold` the tracker is re-initialized on it (catching up through buffered
  frames); above `iou_calibrate_threshold` it is only logged as a confirmation; in between,
  nothing happens.
- A YOLO box that also jumps away from both the KF prediction and the previous box must
  repeat 3 times before it is accepted.
- `lost_max_count` consecutive YOLO runs without a detection declare "Target lost" and
  return to detection.
- A tracker box that jumps away from both references is not fed to the KF for up to 3
  frames (the KF prediction is published instead); then the tracker is re-initialized. The
  position threshold scales with the target (`position_jump_size_ratio`), so a large
  target's own center wander is never taken for a jump.

## Parameters

"Launch" is what `ros2 launch airsim_tracker launch.py` passes; "(inline)" means set
in `launch.py` without a launch argument; "—" means the launch file does not set it, so
the node default applies.

| Parameter | Launch | Node | Meaning |
| --- | --- | --- | --- |
| `trt_engine_path` | `models/balloon_modelopt_int8.engine` | `drone_int8.engine` | YOLO engine (TensorRT). |
| `nanotrack_backbone`, `nanotrack_head` | `models/nanotrack_*_fp16.engine` | `nanotrack_*_fp32.engine` | NanoTrack engines (TensorRT). |
| `target_class_id` | `0` | `2` | Keep detections with class id ≥ this. |
| `yolo_conf_threshold` | `0.4` | `0.4` | YOLO confidence threshold (also the NMS score threshold). |
| `yolo_nms_threshold` | `0.4` (inline) | `0.4` | YOLO NMS IoU threshold. |
| `yolo_interval` | `4` (inline) | `5` | Run YOLO every N frames while tracking. |
| `iou_reset_threshold` | `0.4` (inline) | `0.3` | YOLO box IoU below this → tracker re-initialized on it. |
| `iou_calibrate_threshold` | `0.8` (inline) | `0.6` | YOLO box IoU above this → confirmation only. |
| `lost_max_count` | `5` (inline) | `100` | Consecutive YOLO runs without a detection before "Target lost". |
| `tracker_type` | `nanotrack` | `nanotrack` | Accepted and ignored: every value builds the NanoTrack+DCF tracker. |
| `enable_dcf` | `True` | `True` | Fuse the DCF center. |
| `dcf_fixed_template` | `True` | `True` | Learn the DCF template only at init and re-anchor. |
| `dcf_lambda` | `0.0001` | `1e-4` | DCF filter regularization. |
| `dcf_learning_rate` | — | `0.01` | Online DCF learning rate (only with `dcf_fixed_template:=false`). |
| `dcf_psr_thresh` | — | `5.0` | DCF peak-to-sidelobe ratio below which it re-anchors on NanoTrack. |
| `roi_scale_factor` | — | `2.0` | YOLO ROI = tracked or predicted box × this (× 1.5 more before the first lock), at least 320 px. |
| `max_box_area_ratio` | — | `0.8` | Drop a box wider or taller than this fraction of the image it was found in. |
| `max_position_jump` | — | `150.0` | Absolute position-jump threshold, px. |
| `max_size_jump_ratio` | — | `2.0` | Size jump: width or height ratio above this, or below its reciprocal. |
| `position_jump_size_ratio` | — | `1.0` | Position threshold = `max(max_position_jump, this × longer side of the larger box)`. |
| `capture_rate` | `30.0` | `30.0` | Image request pacing, Hz — the actual capture and render rate. Keep it equal to the AirSim `CaptureFrameRate`; `<= 0` disables pacing. |
| `publish_prediction` | `False` | `False` | Extrapolate box/LOS to the newest `/fpv/gimbal` pose (see above). |
| `profile` | `False` | `True` | Print a `[prof Nf]` timing line every 60 frames. |
| `show_video` | `True` | `True` | Publish `/airsim/image_raw`; only encoded when it has a subscriber. |
| `enable_gimbal` | `True` | `True` | Deprecated, inactive. |
| `los.rate_filter_tau` | — | `0.12` | LOS rate low-pass, s. |
| `camera.fov_deg`, `camera.width_px`, `camera.height_px` | `72.0`, `1536`, `960` (inline) | same | The simulator camera; set the KF and LOS focal length `f = width_px·0.5 / tan(fov/2)`. No launch argument: a mission run with non-default `--hfov/--img-w/--img-h` leaves the tracker at these values. |
| `airsim.host`, `airsim.port`, `airsim.vehicle_name`, `airsim.camera_name` | — | `127.0.0.1`, `41451`, `Copter`, `0` | AirSim connection. Not launch arguments. |

`radar_launch.py` (the relay radar node) exposes `radar_rate`, `pos_noise_std`,
`range_noise_frac`, `pos_noise_max`, `vel_noise_std`, `delay_min`, `delay_max`,
`target_vehicle`, `interceptor_vehicle` and `require_trigger`; every default equals the
node's. Its topics are `/fpv/radar/target`, `/fpv/radar/interceptor`
(`nav_msgs/Odometry`, world ENU, `header.stamp` = measurement epoch) and
`/fpv/radar_state` (`std_msgs/Int8`, same encoding as `/fpv/tracker_state`).

## Topics

| Topic | Type | QoS | Direction | Content |
| --- | --- | --- | --- | --- |
| `/fpv/target_bbox` | `vision_msgs/Detection2D` | reliable, depth 10 | publish | `header.frame_id="camera_frame"` when valid, `""` when lost; `bbox` center and size in pixels (floats); `header.stamp` = capture time by default; `id="reanchored"` on the first box after a tracker re-init. |
| `/fpv/target_los` | `geometry_msgs/TwistStamped` | reliable, depth 10 | publish | Same stamp; see "Bridge and LOS integration". |
| `/fpv/tracker_state` | `std_msgs/Int8` | reliable, depth 10 | publish | 0 Detecting, 1 Target Found, 2 Tracking, 3 Target Lost; on every change. |
| `/mavros/statustext/send` | `mavros_msgs/StatusText` | reliable, depth 10 | publish | `Tracker: <state>` on every change; `Tracker Started.` / `Tracker Stopped.`. |
| `/airsim/image_raw` | `sensor_msgs/Image` (`bgr8`) | BEST_EFFORT, depth 1 | publish | Annotated frame while tracking (capture timestamp), raw frame in preview (publish timestamp); `frame_id="camera_frame"`. |
| `/fpv/tracker_trigger` | `std_msgs/Header` | reliable, depth 10 | subscribe | `frame_id` `ON` starts detection and tracking, `OFF` stops them. |
| `/fpv/gimbal` | `sensor_msgs/Imu` | BEST_EFFORT, depth 10 | subscribe | Camera orientation from `apm_bridge`; read only by the `publish_prediction` projection. |

## Replaying a recording

The same pipeline can be run on a flight that the on-board `drone_tracker` recorded:
an MJPEG video in drone_tracker's MVVideo format (MJPEG in a `.mov` whose `artist` tag
holds the capture time of the first frame in microseconds) and the ROS 2 bag recorded
with it. Nothing needs the simulator; `ffmpeg` and `ffprobe` have to be on `PATH`.

```bash
ros2 launch airsim_tracker replay_launch.py video:=<recording.mov> bag:=<bag directory>
```

The replay node publishes the same `/fpv/target_bbox`, `/fpv/target_los` and
`/fpv/tracker_state`, but it subscribes to nothing: `/fpv/tracker_trigger` published into
its domain does nothing (the schedule is driven inside the node; stop a replay with
Ctrl-C) and there is no preview image. With `show_video` on (the default here) the annotated
`/airsim/image_raw` is published while frames run.

- **Frames** come from the video at the pace they were captured (60 fps recordings
  play at 60 fps). Like a camera that is polled, a frame that came and went while the
  tracker was busy is not delivered; the count is in the trace (`skipped`), so the set of
  frames processed is the PC's, not the on-board tracker's: compare per frame stamp.
  `frame_stride` makes only every n-th frame due.
- **Camera rotation** at each frame's capture time comes from the bag's `/fpv/gimbal`:
  interpolated between neighbouring samples up to 0.2 s apart, otherwise the nearest
  sample (`pose_pairing:=nearest` always takes the nearest sample, which is what the
  on-board tracker does). No line of sight is published for a frame whose nearest
  sample is more than 0.2 s away, nor without a bag.
- **ON / OFF**: ON `lead` seconds before the first replayed frame (engines load
  meanwhile; the bag's own ON is not used). OFF at the bag's last OFF trigger when it
  falls inside the window or up to half a second after the last frame, else half a
  second after the last frame.
- **Camera**: the image size is the video's. The focal length is the one the recording's
  `session.json` names (`camera.fx`) when that differs by more than 1 % from what
  `camera_fov_deg` gives (default 71.51 deg, the 4 mm lens; 51.28 for 6 mm), else the
  one from `camera_fov_deg`; `intrinsics:=fov` never consults the file. `session.json`
  is looked up next to the video and one directory up: a video copied out of its
  recording folder has none, and the replay then says so once and runs on
  `camera_fov_deg` alone. A video without a usable `artist` tag needs
  `video_start_time` (seconds).
- **Operating point**: the values `launch.py` runs with (a unit test keeps the two
  launch files from drifting apart); `show_video` and `profile` are both on here (`launch.py`
  has them off). `session.json` also records how the
  on-board tracker ran; its thresholds, interval, IoU gates, lost count, jump limits,
  DCF switches and ROI scale are compared with the replay's and every difference is
  warned at start, because the bag's boxes are then not a like-for-like reference. Its
  model files (detector, NanoTrack) are only named.

What a run leaves in `output_dir` (default `~/.ros/airsim_tracker_replay/<timestamp>`,
made by the launch):

- `trace.jsonl` - one JSON object per line:
  - `header`: parameters, engine files, schedule, the bag's triggers, what the on-board
    tracker ran with (`on_board_tracker`, `on_board_source_revision` when the bag's own
    `session.json` names it), `session_found`, `intrinsics_source`, `pose_pairing`,
    `stride`, `rate`;
  - one `frame` record per processed frame: `t`, `frame` (index in the video), `state`
    (0 detecting, 1 target found, 2 tracking, 3 lost), `tracking`, `tracker_box` and
    `bbox` as `x, y, w, h`, `published`, `reanchored`, `pose`, `yolo_lost`,
    `jump_counter`, `wait_ms`, `read_ms`, `proc_ms`. `published` only says that the
    frame's message went out; a box went out when `bbox` is not null;
  - one `yolo` record per detector job: `frame` (the frame it was given),
    `detections`, `roi`, `latency_ms`, `served_frame` (the frame being processed when
    the result came back), `completed` (false when the detector thread died on the job);
  - one `summary`: `frames`, `deliverable`, `processed`, `skipped`, `undelivered`
    (due but never delivered: OFF came first), `detector_deaths`, `yolo_jobs`,
    `yolo_detections`, `warmup_ms`, `proc_ms`, `error`.
- `bag/` - what the node published on `/fpv/target_bbox`, `/fpv/target_los` and
  `/fpv/tracker_state` (`record_bag:=false` skips it; the images only with
  `record_images:=true`). The box stamps are the frames' capture times, exact to the
  microsecond, so they line up with the on-board bag.

The run stays on its own ROS domain (`domain_id`, default 97; discovery on localhost
only): nothing it publishes reaches a simulator or a vehicle. A terminal that should
see its topics needs the same two settings:
`export ROS_DOMAIN_ID=97 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`.

Useful variations:

| command | for |
|---|---|
| `frame_stride:=2` | a 60 fps recording the way a 30 fps camera would deliver it (the rate the frame-counted settings were tuned at) |
| `rate:=0.5` | slow motion: twice the time per frame, so only a stall longer than 33 ms skips a frame |
| `start_offset:=4.0 duration:=4.0` | one stretch of the video only (the decoder is sought to it; Motion-JPEG has only key frames, so that is exact to the frame) |
| `lead:=0.0` | the tracker switched on when the first frame is due. The engines load while frames are already due, so the first frames are skipped (the log says how many) - a cold start neither the simulator node nor the on-board tracker makes |
| `pose_pairing:=nearest` | the on-board tracker's way of pairing frames with `/fpv/gimbal` |
| `yolo_conf_threshold:=0.5 yolo_nms_threshold:=0.45 enable_dcf:=False position_jump_size_ratio:=0.0` | the settings the on-board tracker of the 2026-12-23 recordings ran (all but the two 14:06 6 mm sessions, which also ran `yolo_interval:=2 iou_reset_threshold:=0.65`) |
| `show_video:=false` | no annotated `/airsim/image_raw` (on by default; it slows the loop a little) |
| `record_images:=true` | record the annotated image into `bag/` as well (6.9 MB a frame at 1920x1200) |

An unknown launch argument or parameter name stops the run (`rat:=2.0` would
otherwise replay at rate 1.0 without a word); so do a detector thread that keeps
dying, a missing engine file, a tracker that does not run on the warm-up frame, and a
video that is not MJPEG.

To set the replay against what the on-board tracker published on the same frames:

```bash
tools/replay_report.py --trace <run>/trace.jsonl [--video] [--lang zh]
```

(needs `matplotlib`; `--lang zh` also Pillow and a Chinese font) writes `metrics.md`
(which tracker has a box on which frames, first box against the MISSION trigger, centre
distance and width ratio where both have one, steadiness, timings, one line per second),
`metrics.json`, `timeline.png` (three panels on one time axis) and, with `--video`,
`review.mp4`: every frame of the recording with both trackers' boxes, whole frame and
zoom, at the recording's own pace, each box on its exact extent. Blue: the on-board
tracker's box; thick orange: the box the replay publishes (after its Kalman filter,
what the interceptor gets); dashed teal: the replay's tracker box before that filter.

Known limits, for reading a replay against the on-board boxes: `publish_prediction`
stays off (no live `/fpv/gimbal` stream; the pose is looked up at the capture time
instead); MISSION / DISMISS triggers are not replayed (the tracker ignores them); the
`[prof]` line's `delta` means nothing here; the frames are the JPEG (quality 90)
re-decode of the luma the on-board tracker saw uncompressed, decoded after their
capture time (about 2.4 ms of a 16.7 ms frame); the bag's `/fpv/gimbal` is rate-limited
by the recorder (732 of 1173 samples on the 2026-12-23 recording), and the on-board
tracker used the nearest sample where the replay interpolates; the on-board tracker
ran a different detector (an RKNN fine-tune) and a different NanoTrack (separate
template and search backbones), so its boxes and the replay's differ by model, not
only by pipeline; and its `lost_max_count` is not the same quantity (the on-board C++
also counts low-IoU re-anchors and unconfirmed jumps).

## Tests

Focused tests do not load TensorRT/CUDA or require a running simulator:

```bash
source /opt/ros/jazzy/setup.bash
PYTHONPATH=$PWD:$PYTHONPATH python3 -m pytest -q test   # 211 tests
```

They cover the LOS estimator (`test_target_los.py`, including the box/LOS pair of
both nodes), what `publish_detections` publishes (`test_publish_detections.py`),
box-jump detection (`test_box_jump.py`) and the replay: the video reader and its
pacing (`test_video_source.py`), pose timeline, schedule, trace and bag reading
(`test_replay_support.py`), the replay node's own methods and the seams of
`AirSimTrackerNode` it relies on (`test_replay_node.py` - one of these failing after a
change to `airsim_tracker_node.py` means the replay needs the same change), the
launch file against `launch.py` (`test_replay_launch.py`) and the report made of a
trace (`test_replay_report.py`).

The replay also has tests that start ROS nodes (on a private domain, localhost only)
and run the real node end to end with stand-ins for the CUDA context, the tracker
engines and the detector thread - no GPU, no TensorRT; they only run with the variable
set:

```bash
AIRSIM_TRACKER_REPLAY_INTEGRATION=1 PYTHONPATH=$PWD:$PYTHONPATH python3 -m pytest -q test/test_replay_integration.py   # 18 tests
```

End-to-end runs in the simulator are manual: fly a moving target with
`target_test.py` (repo root) and watch `/fpv/target_bbox` with `profile:=true`.
