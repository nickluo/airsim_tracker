# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

ROS2 (`ament_python`) package that tracks a target in **Cosys-AirSim** simulation: a TensorRT YOLO engine detects the target every few frames, a **NanoTrack + hand-written grayscale DCF fusion** follows it frame-to-frame, and a hand-rolled Kalman filter smooths the box, publishing it by default at the image capture time (stamped accordingly); only with `publish_prediction` on (default off) does it extrapolate the box to the newest `/fpv/gimbal` pose. It is one package in the `fpv_ws` workspace and feeds the sibling `drone_interceptor` package via `/fpv/target_bbox`; the interceptor de-rotates each box at its own stamp and compensates the latency itself.

**Workspace root:** `/media/nick/data/workspace/fpv_ws` (this package is at `src/airsim_tracker`). **ROS distro: Jazzy** (`/opt/ros/jazzy`, Python 3.12). The AirSim client is **`cosysairsim`** (Cosys-AirSim fork), not Microsoft's `airsim`.

## Build & Run

```bash
cd /media/nick/data/workspace/fpv_ws
colcon build --packages-select airsim_tracker --symlink-install   # ament_python: edits reflect without rebuild
source install/setup.bash
```

```bash
ros2 launch airsim_tracker launch.py            # full vision pipeline (YOLO + NanoTrack+DCF + KF); the gimbal is apm_bridge's
ros2 launch airsim_tracker emu_launch.py        # emulation mode: no detector, synthetic bbox from ground-truth pose
ros2 launch airsim_tracker radar_launch.py      # simulated relay radar (10 Hz noisy+delayed tracks for both vehicles)
ros2 launch airsim_tracker launch.py enable_dcf:=false profile:=true   # A/B the DCF fusion, with the [prof] timing line
ros2 run airsim_tracker airsim_tracker_node --ros-args \
    -p trt_engine_path:=<ws>/install/airsim_tracker/share/airsim_tracker/models/balloon_modelopt_int8.engine \
    -p nanotrack_backbone:=<ws>/install/airsim_tracker/share/airsim_tracker/models/nanotrack_backbone_fp16.engine \
    -p nanotrack_head:=<ws>/install/airsim_tracker/share/airsim_tracker/models/nanotrack_head_fp16.engine   # node directly
```

To run the same pipeline on a flight recorded by the on-board `drone_tracker` (MJPEG video in
its MVVideo format + the ROS 2 bag recorded with it), with no simulator:
`ros2 launch airsim_tracker replay_launch.py video:=<recording.mov> bag:=<bag directory>` —
`launch/replay_launch.py` starts `airsim_replay_tracker_node` (`airsim_tracker/replay_tracker_node.py`,
a subclass of `AirSimTrackerNode` that replaces the image source, the capture-time pose, the ON/OFF
schedule and the stamping of the published box, and does without the preview and the
`/fpv/tracker_trigger` subscription; `airsim_tracker_node.py` itself is untouched).
`tools/replay_report.py` sets a replay's trace against the on-board tracker's boxes of the same
frames (tables, a timeline figure, a review video). See "Replaying a recording" in
`README_TRACKER.md` for the arguments, the trace and the limits.

Running the node directly needs the three engine paths: the node's own defaults are bare file names, which only resolve from the `models/` directory. It also runs on the node's declared defaults (`yolo_interval` 5, `target_class_id` 2, `lost_max_count` 100, `profile` on), not on `launch.py`'s. In the acceptance stack nobody launches the tracker by hand: `betaflight/src/test/sitl/airsim_intercept_mission.py` starts it as `ros2 launch airsim_tracker launch.py show_video:=True publish_prediction:=False` and waits for `/fpv/target_bbox`.

`launch.py` exposes args: `trt_engine_path`, `nanotrack_backbone`/`nanotrack_head` (engine files, resolved under the package share `models/`), `target_class_id` (default `0`), `yolo_conf_threshold` (default `0.4`), `tracker_type` (default `nanotrack`; any other value is accepted and silently ignored — every value builds the NanoTrack+DCF tracker), `enable_gimbal` (deprecated, inactive), `show_video`, `profile`, `capture_rate`, `publish_prediction`, and the DCF knobs `enable_dcf`, `dcf_fixed_template`, `dcf_lambda`. More defaults are set inline in `launch.py`, not as arguments: `yolo_interval:=4` (YOLO and the UE editor share the GPU; at 2 the detection cascade came in bursts and dented the editor's frame rate), `yolo_nms_threshold:=0.4`, `iou_reset_threshold:=0.4`, `iou_calibrate_threshold:=0.8`, `lost_max_count:=5`, and the camera intrinsics `camera.fov_deg:=72.0`, `camera.width_px:=1536`, `camera.height_px:=960` (the simulator camera; a mission run with non-default `--hfov/--img-w/--img-h` leaves the tracker at these values). All of these override the node's declared defaults, so read `launch.py`, not the `declare_parameter` lines, for what a launch actually runs with. The full table is in `README_TRACKER.md`.

> Note (2026-12-17): `README_TRACKER.md` (usage, parameters, topics) and the top of `PERFORMANCE.md` (where the time goes, what the knobs do) describe the current runtime. `PYTRACKING_FIX.md` and `UPDATE_SUMMARY.md` are dated records of the CSRT/PyTracking era (2025-09) kept behind a status header, and so is the backend comparison at the bottom of `PERFORMANCE.md`: none of those backends is in the runtime. `scripts/run_tracker.sh` is a leftover of that era and does not work. Trust the code/launch files over any doc.

## Dependencies (several are NOT in package.xml)

`package.xml` declares `rclpy`, `sensor_msgs`, `geometry_msgs`, `std_msgs`, `mavros_msgs`, `vision_msgs`, `cv_bridge`. The runtime also requires, undeclared:

- **`cosysairsim`** — AirSim client (system pip).
- **`tensorrt` + `pycuda`** — YOLO detection and NanoTrack inference. Critically, each GPU thread creates and manages its **own PyCUDA context** (`cuda.Device(0).make_context()`); do not import `pycuda.autoinit` (commented out on purpose in `nanotrack.py`).
- **`opencv`** (mainline) — `cv2.dnn.NMSBoxes`, `getRectSubPix`, drawing. `opencv-contrib` is **no longer required** (it was only for `cv2.TrackerCSRT_create`, which has been removed).
- **`scipy`**, **`numpy`**. The DCF (`dcf_tracker.py`) is pure numpy — no torch, no CUDA.
- **`ffmpeg` and `ffprobe`** on `PATH` — the replay's video reader (`video_source.py`). The report tool `tools/replay_report.py` needs **`matplotlib`**, and Pillow plus a Chinese font for `--lang zh`. `rosbag2_py` and `ros2bag` (the replay) are declared in `package.xml`.
- `nav_msgs` (Odometry) is used but not declared: the emu node subscribes `/fpv/odom`, the radar node publishes it. It resolves at runtime because other workspace packages pull it in; `rosdep` will not install it.
- **`torch`** is NOT a runtime dependency anymore. It is only needed if you run the legacy scripts that still import the vendored `pytracking` (`test_trackers.py`, `scripts/test_ros2_import.py`, `run_video.py`) — none of which the tracker node uses.

## Testing

Unit tests that need neither TensorRT nor a simulator live in `test/` (211 tests: the line-of-sight estimator and the published box/LOS pair — `test_target_los.py`, `test_publish_detections.py` — box-jump detection — `test_box_jump.py` — and the replay's video reader, pose timeline, schedule, node seams, launch file and report — `test_replay_*.py`, `test_video_source.py`; the node methods are lifted out of the source through `ast`, so the GPU pipeline is never imported). `test_replay_integration.py` (18 tests) runs the replay node end to end with stand-ins for the GPU pieces; it starts ROS nodes on a private domain and only runs when asked to: `AIRSIM_TRACKER_REPLAY_INTEGRATION=1 PYTHONPATH=$PWD:$PYTHONPATH python3 -m pytest -q test/test_replay_integration.py`. Without it:
`source /opt/ros/jazzy/setup.bash && PYTHONPATH=$PWD:$PYTHONPATH python3 -m pytest -q test`,
or `colcon test --packages-select airsim_tracker` from the workspace root. The linters are
commented out in `package.xml`. End-to-end verification is manual:

- `target_test.py` (repo root) — arms the `TargetDrone`, scales it 1.5x, lifts it 70 m and flies it in a circle (radius 40 m at 10 m/s, hard-coded) so you have a moving target for end-to-end runs. This is the main way to validate the full pipeline.
- A/B the DCF fusion against pure NanoTrack: `ros2 launch airsim_tracker launch.py enable_dcf:=true profile:=true` vs `enable_dcf:=false profile:=true`, watch frame-to-frame center jitter on `/fpv/target_bbox` and the `[prof Nf] dt|rpc|body|pub|delta` line the node prints every 60 frames with `profile` on (the launch default is off, the node's own default on).
- `airsim_tracker/test_trackers.py`, `scripts/test_ros2_import.py` — **legacy**: they smoke-test the now-unwired PyTracking. Still runnable because `pytracking/` is kept on disk, but they do not reflect the runtime.
- The DCF math can be sanity-checked standalone by stubbing `nanotrack` (`sys.modules['nanotrack'] = ...`) and exercising `GrayscaleDCF.init/update` on a synthetic shifted patch — the parabolic sub-pixel fit localizes to < 1 px.

## Architecture (big picture)

The main node `AirSimTrackerNode` (`airsim_tracker/airsim_tracker_node.py`; node name `airsim_tracker` under `launch.py`) is **multi-threaded**. Detection and tracking run only while `/fpv/tracker_trigger` says so (`frame_id == "ON"` starts, `"OFF"` stops); the image preview runs from node start. Four execution contexts:

1. **ROS spin thread** (main thread) — `/fpv/tracker_trigger` (`std_msgs/Header`) and `/fpv/gimbal` (`sensor_msgs/Imu`, published by `apm_bridge`, BEST_EFFORT depth 10). `gimbal_callback` stores `(stamp, R_cam)` in `camera_history` (last 100 samples; the orientation is already ENU). Only the `publish_prediction` projection reads that history — the per-frame camera orientation otherwise comes with each AirSim image (`response.camera_orientation`, NED→ENU in `quat2rot_from_ned2enu`).
2. **`preview_loop()` thread** (daemon) — started at node start. While tracking is off and something subscribes to `/airsim/image_raw`, it pulls frames on its own AirSim client and publishes them unannotated. A trigger ON stops it (the main loop then owns the image topic, annotated); OFF starts it again.
3. **`process()` thread** — per-frame loop, started by trigger ON. Own AirSim client, pulls frames via `simGetImages` paced to `capture_rate`, creates a CUDA context when `tracker_type == 'nanotrack'` (needed for the NanoTrack engines), runs `process_frame_callback` (the pipeline below) and restarts the TRT thread if it died.
4. **`trt_worker()` thread** — async YOLO detection on its own CUDA context. Communicates through the **module-level `shared_data` dict guarded by `shared_data["lock"]`** (`frame_to_process`, `roi_info`, `frame_id`, `new_detections`, `detection_ready`, `processed_frame_id`, `idle`, `trt_thread_dead`). Detection cascade: **ROI crop → full image → overlapping tiles** (short side split in 2, long side in as many parts as keeps them near-square — 2×3 = 6 tiles for 1536×960 — with 20 % overlap), first strategy to find the target wins; keeps the highest-confidence box among those with class id ≥ `target_class_id`.

**Per-frame pipeline** (`process_frame_callback`): read frame + capture-time camera pose → KF prediction (ROI and jump reference) → not initialized: hand the frame to YOLO; initialized: `tracker.update`, jump check, YOLO every `yolo_interval` frames → consume any ready YOLO result → KF update → publish box + LOS. The hard parts:

- **Tracker = NanoTrack + grayscale DCF fusion** (`airsim_tracker/dcf_tracker.py`, wrapped by `TrackerWrapper`). CSRT and PyTracking have been removed from the runtime. YOLO is **not** run every frame — only every `yolo_interval` frames (or when uninitialized) for calibration/re-init; the tracker runs every frame. `TrackerWrapper` exposes the same `initialize(frame, bbox)` / `update(frame) → (ok, bbox)` contract and `tracker_type='nanotrack'`, so the node's catch-up / jump-suppression / KF logic is unchanged.
- **`NanoDcfTracker`** owns a **persistent** `NanoTracker_trt` (TRT engines load once and are reused across YOLO re-inits via the `can_reuse_nanotrack` branch in `initialize_tracker_from_box`) plus a `GrayscaleDCF`. Each `update()`: NanoTrack gives a robust box + scale; the DCF locks a low-jitter **center** in a local search window. **Output box = (DCF center, NanoTrack size).** NanoTrack's size is itself a first-order filter (`track_lr` 0.348 in `nanotrack.py`), so a box that is changing size lags the true size by a few frames.
- **`GrayscaleDCF`** — numpy-only MOSSE-style correlation filter at a fixed 96×96 model resolution (patches are resized, so the filter shape is scale-invariant; NanoTrack owns scale). Hann window + per-patch normalization; filter `H = A/(B+λ)` with **λ = 1e-4 regularization**. **Fixed-template by default** (`dcf_fixed_template=True`): the filter is learned once at `init` and on re-anchor, **not** updated per frame — this keeps background from contaminating the filter and eliminates update-induced center micro-jumps. Sub-pixel center via parabolic fit on the response peak; **PSR** (peak-to-sidelobe ratio) is the confidence.
- **Re-anchor gate**: if the DCF center diverges from NanoTrack's center beyond `0.5×mean(size)`, or PSR < `dcf_psr_thresh` (default 5.0), the DCF trusts NanoTrack and re-learns its template at NanoTrack's box. Slow appearance changes are thus handled by NanoTrack-driven re-anchoring, not by the filter adapting. (Set `dcf_fixed_template:=false` to instead let the filter slowly adapt online with `dcf_learning_rate`, default 0.01.)
- **Delayed-measurement handling via `frame_buffer`** (last 30 frames, tagged by `frame_id`). When an async YOLO result returns, the code finds the *historical* frame it corresponds to and calls `catchup_tracker()`: re-init the tracker on that old frame, then fast-forward through the intervening frames. This is how YOLO latency is absorbed.
- **YOLO result acceptance**: the YOLO box is compared with the tracker box of the *same* frame by IoU. Below `iou_reset_threshold` the tracker is re-initialized on it; above `iou_calibrate_threshold` it is only logged as a confirmation; in between nothing happens. `lost_max_count` consecutive YOLO runs without a detection declare the target lost and return to detection.
- **Jump suppression** (`is_box_jump`): if the tracker box jumps from *both* the KF prediction *and* the previous box beyond thresholds, it's treated as a distractor — feed the KF prediction instead for up to 3 frames before forcing re-init. Separate `yolo_jump_count` logic does the same for YOLO detections: a jumping YOLO box must repeat 3 times before it is accepted. The position threshold scales with the target: `max(max_position_jump [px], position_jump_size_ratio × longer side of the larger box)` (defaults 150 px / 1.0) — a centre excursion shorter than the target's own size is never a jump, so a balloon filling hundreds of pixels at close range (border clipping, detector jitter) is not dropped. The size-ratio rule (`max_size_jump_ratio`) is unchanged. Tests: `test/test_box_jump.py`.

**Kalman filter** (`airsim_tracker/kalman_filter.py`) — hand-rolled, 6D state `[cx, cy, w, h, vx, vy]`, 4D measurement. Three things make it non-standard:

- **Camera-rotation compensation.** State lives in pixel/camera-ray space; `_rotate_predict` rotates the target ray by the relative camera rotation `R_rel = R_cam.T @ last_R` between frames, so predictions stay valid as the camera/gimbal moves. This is why `R_cam` is threaded through every predict/update call.
- **Retroactive (backtracking) update.** `update()` keeps a `history` deque of `(ts, x, P, R)`; a delayed measurement is applied at its own timestamp, then all later history entries are re-propagated. Handles out-of-order measurements correctly.
- **`predict_only()`** is read-only (no state/history mutation) — used for "where is it right now" realtime queries. `predict()` mutates; only the emu node calls it. The published `/fpv/target_bbox` is the **`predict_only` box**, not the raw tracker box: evaluated at the capture time by default, at the newest `/fpv/gimbal` pose only with `publish_prediction` on (`prediction_reference`). The low-latency projection is not something the interceptor relies on — it de-rotates each box at its own stamp and compensates the latency itself. The DCF's stable center flows in as a lower-noise measurement, smoothing the KF output.

**Two nodes, same `/fpv/target_bbox` topics:**

- `airsim_tracker_node` (entry point, `launch.py`) — full pipeline above.
- `airsim_emu_tracker_node` (`emu_launch.py`) — no detector/tracker. A `CameraModel` projects the ground-truth `TargetDrone` pose (`simGetObjectPose`) into a synthetic, noisy 2D bbox (0.8 m target, 1 px noise), using the camera pose of the `/fpv/odom`-driven state sample nearest the image stamp; then runs the **same** `KalmanFilter` class with its own noise settings. Use it to test the downstream interceptor without a trained detector. It publishes the same pair (`/fpv/target_bbox` + `/fpv/target_los`, empty `frame_id` when the target is out of the FOV; `test_emu_publishes_same_los_contract`), but on a different timing contract: a 50 Hz timer publishes `filter.predict(time.time(), …)` and stamps the box with the **publish time**, not the capture time. It is not gated by `/fpv/tracker_trigger`, and it needs `/fpv/odom` from `apm_bridge` and an X display (`cv2.imshow`).

**Third node — `radar_relay_node` (`radar_launch.py`), a simulated relay radar:**

Feeds the `drone_interceptor` node's mid-course guidance (radar relay, optional) so the interceptor can fly at the target
before it is ever inside the camera FOV. Independent of the vision pipeline — different topics,
different consumer path.

- Reads `simGetGroundTruthKinematics` for **both** `TargetDrone` and `Copter`, converts NED→ENU, and
  publishes each as `nav_msgs/Odometry` on `/fpv/radar/target` and `/fpv/radar/interceptor` at 10 Hz.
  `twist.linear` is **world-frame** (a radar measures ground velocity), unlike the body-FLU twist of
  the `/fpv/odom` that `apm_bridge` publishes.
- Error model: position 1-sigma = `pos_noise_std + range_noise_frac * slant_range`, capped at
  `pos_noise_max` (defaults give ~2-3 m, inside the 1-5 m spec); velocity 1-sigma `vel_noise_std`.
- Latency: each sample goes into a release queue and is published `delay_min..delay_max`
  (50-100 ms) later. **`header.stamp` stays the measurement epoch**, which is the only reason the
  consumer can recover and compensate the lag — do not "fix" it to the publish time.
- `/fpv/radar_state` (`std_msgs/Int8`) uses the **same encoding as `/fpv/tracker_state`**
  (0 searching, 2 tracking, 3 lost). `apm_bridge` lets the MISSION trigger through on a radar lock
  alone (`in_tracking || radar_tracking`), before vision has acquired. Once locked, a drop reports 3
  directly (never falls back through 0) so a consumer gating on `== 2` sees it on the same sample.
- Gated by `/fpv/tracker_trigger` ON/OFF like the vision node (MISSION is ignored — the relay must
  keep reporting through the engagement). `radar.require_trigger:=False` makes it free-running.
  On OFF the release queue and lock counters are cleared, so a restart cannot emit a pre-trigger
  sample or leave a stale TRACKING state.
- `radar_launch.py` exposes `radar_rate`, `pos_noise_std`, `range_noise_frac`, `pos_noise_max`,
  `vel_noise_std`, `delay_min`, `delay_max`, `target_vehicle`, `interceptor_vehicle` and
  `require_trigger`; every default equals the node's.

**Vendored upstream libraries — kept on disk, NOT used by the runtime:**

- `airsim_tracker/pytracking/` (DiMP/PrDiMP) and `airsim_tracker/ltr/` (its training lib, incl. `ltr/external/` TensorRT ONNX-export + plugins) are **no longer imported by the node** — the PyTracking import block was removed on 2026-07-01, with CSRT. They remain on disk only so the legacy test scripts still run. Treat as dead code; do not edit casually (their own READMEs included), and do not re-wire into the tracker.

## Coordinate-frame conventions (silent-bug zone)

AirSim is **NED** world / **FRD** body; ROS is **ENU** world / **FLU** body (REP-103). The main node's
only remaining conversion is `quat2rot_from_ned2enu()`, applied to the camera orientation that AirSim
returns with each image:

- `R_enu = R_N_E · R_ned · R_Bn_Be` with two explicit matrices: `R_N_E` (NED world → ENU world:
  `x_enu = y_ned, y_enu = x_ned, z_enu = -z_ned`) and `R_Bn_Be` (NED body → ENU body: `x` same sign,
  `y` and `z` negated).
- `/fpv/gimbal` arrives already in ENU from `apm_bridge` and is stored as is.
- AirSim position NED→ENU (swap x/y and negate z) survives only in the emu node (`get_state`) and the
  radar node (`ned_to_enu`).

Gimbal control, with its angular-velocity and Euler FRD→FLU conversions, is `apm_bridge`'s: the
tracker's own `gimbal_control_loop` was removed on 2026-10-13. Respect these when touching anything
orientation-related.

## Other gotchas

- **Each image-pulling thread creates its own `airsim.MultirotorClient()`** (`process`, `preview_loop`;
  the emu node likewise keeps one client for state and one for images). `trt_worker` uses no AirSim
  client — it only runs TensorRT on frames handed over through `shared_data`. Do not share one client
  across threads.
- **Images are grayscale expanded to 3 channels.** With `"CaptureGrayscale": true` in
  `airsim_settings.json` AirSim returns single-channel luma (BT.601, computed on the UE side) and
  `read_image_from_airsim` only copies it back to 3 channels — a third of the BGR RPC payload. Without
  it the node does BGR→gray→BGR. Either way the YOLO path sees 3-channel gray; the DCF re-derives
  grayscale from it.
- **Camera intrinsics feed the KF and LOS focal length** (`f = width_px·0.5 / tan(fov/2)`). Node and
  launch defaults agree on **72° / 1536×960**, matching camera 0 in `airsim_settings.json`
  (upright-mounted since 2026-12-14: camera `Pitch` 90) — these must match the simulator camera or the
  KF ray model and the LOS will be wrong. `launch.py` has no argument for them: a mission run with
  non-default `--hfov/--img-w/--img-h` leaves the tracker at these values.
- **Capture pace is render pace**: the engine renders on demand, so the tracker's `capture_rate`
  request pacing is the actual capture rate. Keep it equal to `CaptureFrameRate` in the AirSim settings
  (30 Hz in `airsim_settings.json`).
- **Models** (`models/`, installed as `data_files`): the live ones are the YOLO `*.engine`
  (`balloon_modelopt_int8.engine` is the launch default; also `balloon_int8.engine`, `drone_int8.engine`)
  and the NanoTrack `nanotrack_backbone_*`/`nanotrack_head_*` engines (launch uses the `fp16` pair).
  `dimp18.pth` / `prdimp18.pth.tar` are **legacy/unused** now (PyTracking was unwired) but still
  shipped. TRT engines are GPU/build-specific — don't assume one built elsewhere will load.
- Comments are intentionally mixed English/中文, matching the rest of the workspace.

## Communication preference

The user prefers terse, low-fluff prose ("caveman" style — drop articles/filler, fragments OK, technical terms exact). Applies to chat only; **code, commits, and PRs are written normally.** Drop the terse style for security warnings, irreversible actions, or when the user seems confused. (Same convention as the sibling `drone_interceptor/CLAUDE.md`.)
