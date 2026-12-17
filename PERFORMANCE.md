# AirSim Tracker Performance

Current runtime (2026-12-17): TensorRT YOLO + NanoTrack with a grayscale DCF + a Kalman
filter. This file starts with where the time goes in that pipeline and which knobs move
it. The CSRT / DiMP18 / PrDiMP18 comparison it used to be is kept at the bottom as a
dated record — none of those backends is in the runtime any more.

## Where the time goes

Each frame on the `process()` thread, in order:

1. `simGetImages` RPC, decode, gray→BGR copy — reported as `rpc`.
2. Tracking and detection bookkeeping (NanoTrack + DCF inference, YOLO hand-over, KF) —
   `body`.
3. `cv2_to_imgmsg` and the publish of `/airsim/image_raw`, only when the topic has a
   subscriber — `pub`. The node's own comment puts it at ~5-15 ms per 4.4 MB frame.

YOLO runs on its own thread and is not on this path, but it shares the GPU with the UE
editor and with NanoTrack.

## Measuring

`profile:=true` (a launch argument; the launch default is off, the node's own default on)
prints one line every 60 frames:

```text
[prof <n>f] dt <mean>/<p95>/<max> | rpc <mean>/<p95>/<max> | body <mean>/<p95>/<max> | pub <mean>/<p95>/<max> | delta <mean>/<p95>/<max> | worst=<stage> | gc=(gen0,gen1,gen2)
```

Mean / p95 / max in ms over the last 60 frames. `dt` is the real wall interval between
frames; `rpc`, `body`, `pub` are the stages above; `delta` is wall time minus the frame's
AirSim stamp; `worst` is the stage with the largest max; `gc` is Python's
`gc.get_count()` — a third (gen-2) count that keeps climbing and then drops is the
signature of a GC pause.

## What moves it

- **`capture_rate` (30 Hz).** The engine renders on demand, so the tracker's request
  pacing is the actual capture and render rate. Keep it equal to `CaptureFrameRate` in the
  AirSim settings.
- **`yolo_interval` (4).** YOLO and the UE editor share the GPU. At 2, the detection
  cascade (ROI → full image → tiles) came in bursts and dented the editor's frame rate,
  which is why the launch default is 4.
- **ROI-first detection.** While a KF prediction or a tracker box exists, YOLO runs on a
  crop around it (`roi_scale_factor` 2.0, at least 320 px) instead of the full image; the
  full image and then the tiles are only tried when the crop yields nothing.
- **`show_video` (true).** The debug image costs nothing unless something subscribes.
  `ros2 topic hz /airsim/image_raw` is itself a subscriber, so measuring the topic adds
  the cost back.
- **Grayscale capture** (`"CaptureGrayscale": true` in the AirSim settings). The RPC
  carries one channel instead of three.
- **Deterministic GC** is built in (a collection every 300 frames) but off
  (`_gc_collect_frame = None`, hard-coded in the node): turn it on only if the `gc=` field
  of the profile line shows the pause signature.

## History: backend comparison of 2025-09

The section below is the original content of this file, kept as written (only the heading
levels were lowered to fit under this one). CSRT and PyTracking were removed from the
runtime on 2026-07-01, `tracker_launch.py` does not exist, and the commands and log lines
below no longer work.

### AirSim Tracker Performance Comparison

#### Tracker Algorithms Comparison

| Feature | CSRT | DIMP18 | PrDiMP18 |
|---------|------|---------|----------|
| **Speed** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| **Accuracy** | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Robustness** | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **GPU Memory** | None | ~2GB | ~3GB |
| **CPU Usage** | Low | Medium | High |

#### Detailed Comparison

##### CSRT (Discriminative Correlation Filter with Channel and Spatial Reliability)
- **Type**: Traditional computer vision
- **Speed**: ~100+ FPS on CPU
- **Memory**: <100MB RAM
- **Best for**: 
  - Real-time applications
  - Resource-constrained environments
  - Simple tracking scenarios
  - When GPU is not available

- **Limitations**:
  - Sensitive to appearance changes
  - Poor performance with occlusions
  - Drift over long sequences

##### DIMP18 (Discriminative Model Prediction)
- **Type**: Deep learning-based
- **Speed**: ~30-50 FPS on GPU
- **Memory**: ~2GB GPU memory
- **Best for**:
  - Balanced accuracy and speed
  - General-purpose tracking
  - Moderate appearance changes
  - Medium-duration sequences

- **Advantages**:
  - Good balance of speed and accuracy
  - Robust to appearance changes
  - Less prone to drift than CSRT

##### PrDiMP18 (Probabilistic Regression DIMP)
- **Type**: Deep learning-based (state-of-the-art)
- **Speed**: ~20-30 FPS on GPU
- **Memory**: ~3GB GPU memory
- **Best for**:
  - High-accuracy requirements
  - Complex tracking scenarios
  - Long-duration sequences
  - Severe occlusions and appearance changes

- **Advantages**:
  - Highest accuracy
  - Very robust to occlusions
  - Excellent long-term tracking
  - Handles complex appearance changes

#### Use Case Recommendations

##### 🚀 Real-time FPV Racing
- **Recommended**: CSRT
- **Why**: Low latency, no GPU dependency

##### 🎯 Precision Tracking
- **Recommended**: PrDiMP18
- **Why**: Highest accuracy, robust to challenges

##### ⚖️ Balanced Performance
- **Recommended**: DIMP18
- **Why**: Good accuracy with reasonable speed

##### 📱 Edge Devices / Embedded Systems
- **Recommended**: CSRT
- **Why**: Low resource requirements

#### Configuration Tips

##### For Maximum Speed
```bash
# Use CSRT with minimal YOLO frequency
ros2 launch airsim_tracker tracker_launch.py \
    tracker_type:=csrt \
    yolo_interval:=10
```

##### For Maximum Accuracy
```bash
# Use PrDiMP18 with frequent YOLO calibration
ros2 launch airsim_tracker tracker_launch.py \
    tracker_type:=pytracking \
    pytracking_name:=dimp \
    pytracking_param:=prdimp18 \
    yolo_interval:=3
```

##### For Balanced Performance
```bash
# Use DIMP18 with moderate YOLO frequency
ros2 launch airsim_tracker tracker_launch.py \
    tracker_type:=pytracking \
    pytracking_name:=dimp \
    pytracking_param:=dimp18 \
    yolo_interval:=5
```

#### Performance Monitoring

The tracker logs performance information including:
- Frame processing time
- YOLO detection time  
- Tracker update time

Example output:
```
YOLO processed in 25.34 ms
Frame processed in 31.45 ms
[INFO] [airsim_tracker_node]: Tracker initialized with pytracking at: [245, 123, 67, 89]
```

#### Troubleshooting Performance Issues

##### High CPU Usage
- Switch to CSRT tracker
- Increase `yolo_interval` parameter
- Reduce video resolution

##### High GPU Memory Usage
- Use DIMP18 instead of PrDiMP18
- Close other GPU applications
- Reduce batch sizes in YOLO

##### Low Frame Rate
- Check GPU availability: `nvidia-smi`
- Monitor resource usage: `htop`, `nvtop`
- Consider tracker switch based on requirements
