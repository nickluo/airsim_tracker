# AirSim Tracker

ROS 2 (`ament_python`, Jazzy) package that tracks one target in Cosys-AirSim for the
`drone_interceptor` stack: a TensorRT YOLO engine detects the target, NanoTrack fused
with a grayscale DCF follows it frame to frame, and a Kalman filter smooths the box.
This file covers the interfaces, how to run the node and its parameters as of
2026-12-17; `CLAUDE.md` has the internals.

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

## Tests

Focused tests do not load TensorRT/CUDA or require a running simulator:

```bash
source /opt/ros/jazzy/setup.bash
PYTHONPATH=$PWD:$PYTHONPATH python3 -m pytest -q test   # 22 tests
```

They cover the LOS estimator (`test_target_los.py`, including the box/LOS pair of
both nodes), what `publish_detections` publishes (`test_publish_detections.py`) and
box-jump detection (`test_box_jump.py`). End-to-end runs are manual: fly a moving
target with `target_test.py` (repo root) and watch `/fpv/target_bbox` with
`profile:=true`.

## Troubleshooting

- **No box on `/fpv/target_bbox`**: detection only runs after a `/fpv/tracker_trigger`
  ON. Check the node's log for the AirSim connection (`airsim.*` must match the bridge).
- **Engine files**: three are needed (YOLO, NanoTrack backbone, NanoTrack head), installed
  under `install/airsim_tracker/share/airsim_tracker/models/`. TensorRT engines are
  GPU/build-specific — one built elsewhere may not load.
- **No preview image**: it is only encoded when something subscribes; `ros2 topic hz` and
  `rqt_image_view` both count.
- **Frame rate lower than expected**: `capture_rate` paces the engine's on-demand
  rendering, and YOLO shares the GPU with the UE editor (`yolo_interval`); see
  `PERFORMANCE.md` and the `[prof Nf]` line.
- **Box or LOS off by a constant angle**: `camera.*` must match the simulator camera
  (`FOV_Degrees`, `Width`, `Height` in the AirSim settings).
- **`tracker_type:=csrt` / `pytracking`, `tracker_launch.py`, `scripts/run_tracker.sh`**:
  leftovers of the former backends; none of them exists in the runtime any more (see
  `PYTRACKING_FIX.md` and `UPDATE_SUMMARY.md`).
