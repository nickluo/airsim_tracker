# -*- coding: utf-8 -*-
import cv2
import threading
import time
import math
import tensorrt as trt
import pycuda.driver as cuda
import numpy as np
import cosysairsim as airsim
import os
import sys
import gc
from collections import deque
from scipy.spatial.transform import Rotation as R
from .kalman_filter import KalmanFilter

TrackerState = ['Detecting...', 'Target Found', 'Tracking...', 'Target Lost']

# Ensure package dir is on sys.path for sibling module imports
current_dir = os.path.dirname(__file__)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Import NanoTrack + DCF fusion
from nanotrack import NanoTracker_trt, TRT_LOGGER
from dcf_tracker import NanoDcfTracker

# ROS2 Imports
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int8
from std_msgs.msg import Header
from mavros_msgs.msg import StatusText
from sensor_msgs.msg import Image, Imu
from vision_msgs.msg import Detection2D, Detection2DArray, BoundingBox2D, ObjectHypothesisWithPose
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge

# --- Shared Data for Threading ---
# 用于线程间通信的共享数据结构
shared_data = {
    "frame_to_process": None,
    "new_detections": None,
    "roi_info": None,  # 新增：ROI信息 (x, y, w, h, scale_factor)
    "process_new_frame": False,
    "detection_ready": False,
    "idle": True,
    "lock": threading.Lock(),
    "exit_event": threading.Event()
}

class TrackerWrapper:
    """追踪器包装类。运行时只使用 NanoTrack + 灰度 DCF 融合（NanoDcfTracker）：
    NanoTrack 提供鲁棒的框与尺度，DCF 提供低抖动的中心。CSRT/PyTracking 已从运行时移除。"""
    def __init__(self, nanotrack_backbone=None, nanotrack_head=None,
                 enable_dcf=True, dcf_learning_rate=0.01, dcf_psr_thresh=5.0,
                 dcf_lambda=1e-4, dcf_fixed_template=True):
        self.tracker_type = 'nanotrack'
        self.initialized = False
        if not nanotrack_backbone or not nanotrack_head:
            raise ValueError("NanoTrack backbone and head engine paths are required.")
        print(f"Initializing NanoTrack+DCF tracker (enable_dcf={enable_dcf}, "
              f"fixed_template={dcf_fixed_template}, lambda={dcf_lambda}): "
              f"backbone={nanotrack_backbone}, head={nanotrack_head}")
        self.tracker = NanoDcfTracker(
            nanotrack_backbone, nanotrack_head,
            enable_dcf=enable_dcf,
            learning_rate=dcf_learning_rate,
            psr_thresh=dcf_psr_thresh,
            lambda_reg=dcf_lambda,
            fixed_template=dcf_fixed_template)

    def initialize(self, frame, bbox):
        """初始化追踪器"""
        try:
            self.tracker.init(frame, bbox)
            self.initialized = True
            return True
        except Exception as e:
            print(f"Tracker initialization failed: {e}")
            self.initialized = False
            return False

    def update(self, frame):
        """更新追踪器，返回 (ok, bbox)"""
        if not self.initialized:
            return False, None
        try:
            return self.tracker.update(frame)
        except Exception as e:
            print(f"Tracker update failed: {e}")
            return False, None

def iou(boxA, boxB):
    """计算两个边界框的交并比 (Intersection over Union)"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    denominator = float(boxAArea + boxBArea - interArea)
    return interArea / denominator if denominator != 0 else 0.0

def create_overlapping_tiles(img, overlap_ratio=0.2):
    """将图像自适应切分成有重叠的区域。短边固定 2 份，长边自适应最少份数(>=2)使每块尽量正方形。

    算法:
      base_tile = min(h, w) / 2
      n_short = 2, n_long = max(2, round(max(h, w) / base_tile))
      tile_size = L / (n - (n-1) * overlap_ratio)   # 保证 n 块恰好覆盖长度 L 且相邻重叠 = overlap_ratio
      step = tile_size * (1 - overlap_ratio)

    示例: 1920x1200 -> 2x3=6 块(~667x738); 960x960 -> 2x2=4 块(~533x533, 同旧行为)

    Args:
        img: 输入图像
        overlap_ratio: 相邻 tile 的重叠比例 (默认 0.2)
    Returns:
        tiles: [(tile_img, x_offset, y_offset), ...]
    """
    h, w = img.shape[:2]
    base_tile = min(h, w) / 2.0
    n_long = max(2, round(max(h, w) / base_tile))
    if h <= w:
        n_h, n_w = 2, n_long
    else:
        n_h, n_w = n_long, 2

    def _axis_params(length, n):
        tile_size = length / (n - (n - 1) * overlap_ratio)
        step = tile_size * (1 - overlap_ratio)
        starts = [int(round(i * step)) for i in range(n)]
        sizes = []
        for i in range(n):
            s = starts[i]
            e = starts[i + 1] + int(round(tile_size - step)) if i + 1 < n else length
            sizes.append((s, min(e, length)))
        return sizes

    rows = _axis_params(h, n_h)
    cols = _axis_params(w, n_w)
    tiles = []
    for (y0, y1) in rows:
        for (x0, x1) in cols:
            tiles.append((img[y0:y1, x0:x1], x0, y0))
    return tiles

def trt_worker(engine_path, conf_thresh, nms_thresh, target_class_id, max_box_area_ratio=0.8):
    """运行TensorRT推理的工作线程"""
    cuda.init()
    device = cuda.Device(0)
    ctx = device.make_context()
    
    try:
        print("TensorRT worker thread started.")
        with open(engine_path, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())
        
        context = engine.create_execution_context()

        input_name = None
        output_name = None
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                input_name = name
            else:
                output_name = name
        
        if not input_name or not output_name:
            raise RuntimeError("Could not determine input and output tensor names.")

        input_shape = engine.get_tensor_shape(input_name)
        output_shape = engine.get_tensor_shape(output_name)

        h_input = cuda.pagelocked_empty(trt.volume(input_shape), dtype=np.float32)
        h_output = cuda.pagelocked_empty(trt.volume(output_shape), dtype=np.float32)
        d_input = cuda.mem_alloc(h_input.nbytes)
        d_output = cuda.mem_alloc(h_output.nbytes)
        stream = cuda.Stream()

        def preprocess_image(img, input_shape):
            h, w, _ = img.shape
            _, _, input_h, input_w = input_shape
            scale = min(input_h / h, input_w / w)
            # round() not int(): float truncation made 1536*0.33333 -> 639 (not 640),
            # leaving the content ~1px under-sized and the padding asymmetric vs the
            # float dw/dh used in postprocess -> boxes shifted a few px on non-square inputs.
            new_h, new_w = int(round(h * scale)), int(round(w * scale))
            if (new_h == h) and (new_w == w):
                rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                scale_x, scale_y, left, top = 1.0, 1.0, 0, 0
            else:
                resized_img = cv2.resize(img, (new_w, new_h))
                # Return the ACTUAL integer padding applied (not a float half-padding) so
                # the inverse map in postprocess is exact at any resolution/aspect.
                pad_w = input_w - new_w
                pad_h = input_h - new_h
                left, right = pad_w // 2, pad_w - pad_w // 2
                top, bottom = pad_h // 2, pad_h - pad_h // 2
                padded_img = cv2.copyMakeBorder(resized_img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
                rgb_img = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
                scale_x, scale_y = new_w / w, new_h / h
            chw_img = np.transpose(rgb_img, (2, 0, 1))
            normalized_img = chw_img.astype(np.float32) / 255.0
            return np.expand_dims(normalized_img, axis=0), (scale_x, scale_y, left, top)

        def postprocess_output(output, scale_info, img_area=None, offset=(0, 0)):
            """后处理输出，返回框、类别ID和置信度
            Args:
                img_area: 推理图像面积，用于过滤过大的框
                offset: 图像偏移量(x, y)，用于切分图像的坐标映射
            """
            scale_x, scale_y, left, top = scale_info
            output = output.transpose(0, 2, 1)[0]
            scores = np.max(output[:, 4:], axis=1)
            mask = scores >= conf_thresh
            filtered_output = output[mask]
            filtered_scores = scores[mask]
            class_ids = np.argmax(filtered_output[:, 4:], axis=1)
            cx, cy, w, h = filtered_output[:, :4].T
            # Inverse letterbox: subtract ACTUAL left/top pad, divide by per-axis content scale.
            x1 = ((cx - left - w / 2) / scale_x).astype(int) + offset[0]
            y1 = ((cy - top - h / 2) / scale_y).astype(int) + offset[1]
            x2 = ((cx - left + w / 2) / scale_x).astype(int) + offset[0]
            y2 = ((cy - top + h / 2) / scale_y).astype(int) + offset[1]
            boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
            
            # 过滤掉过大的框（如果提供了img_area）
            if img_area is not None:
                valid_mask = [boxes[i][2] / img_area[0] <= max_box_area_ratio and boxes[i][3] / img_area[1] <= max_box_area_ratio
                              for i in range(len(boxes))]
                boxes = [b for i, b in enumerate(boxes) if valid_mask[i]]
                filtered_scores = filtered_scores[valid_mask]
                class_ids = class_ids[valid_mask]
            
            if len(boxes) == 0:
                return [], [], []
            
            indices = cv2.dnn.NMSBoxes(boxes, filtered_scores.tolist(), conf_thresh, nms_thresh)
            final_boxes, final_class_ids, final_scores = [], [], []
            if len(indices) > 0:
                for i in indices.flatten():
                    final_boxes.append(boxes[i])
                    final_class_ids.append(class_ids[i])
                    final_scores.append(float(filtered_scores[i]))
            return final_boxes, final_class_ids, final_scores
        
        # Debug counters for the letterbox/detection logging below.
        _dbg = {'count': 0, 'transform_logged': False}

        def detect_on_image(img, offset=(0, 0)):
            """在图像上执行检测（前处理->推理->后处理）
            Args:
                img: 输入图像
                offset: 图像偏移量(x, y)，用于切分图像的坐标映射
            Returns:
                (boxes, class_ids, scores): 检测结果
            """
            img_h, img_w = img.shape[:2]
            img_area = (img_w, img_h)

            input_tensor, scale_info = preprocess_image(img, input_shape)
            # One-time log of the full-frame letterbox transform (skip small ROI/tile crops).
            if not _dbg['transform_logged'] and img_w >= 1000:
                _dbg['transform_logged'] = True
                _sx, _sy, _lp, _tp = scale_info
                print(f"[yolo-debug] letterbox: img={img_w}x{img_h} -> "
                      f"{int(round(img_w * _sx))}x{int(round(img_h * _sy))} "
                      f"scale=({_sx:.5f},{_sy:.5f}) pad(left={_lp},top={_tp})")
            np.copyto(h_input, input_tensor.ravel())
            cuda.memcpy_htod_async(d_input, h_input, stream)
            context.set_tensor_address(input_name, int(d_input))
            context.set_tensor_address(output_name, int(d_output))
            context.execute_async_v3(stream_handle=stream.handle)
            cuda.memcpy_dtoh_async(h_output, d_output, stream)
            stream.synchronize()
            output_np = h_output.reshape(output_shape)
            
            return postprocess_output(output_np, scale_info, img_area, offset)

        while not shared_data["exit_event"].is_set():
            process_flag = False
            local_frame = None
            local_roi_info = None
            local_frame_id = None
            with shared_data["lock"]:
                if shared_data["process_new_frame"]:
                    process_flag, local_frame = True, shared_data["frame_to_process"]
                    local_roi_info = shared_data["roi_info"]
                    local_frame_id = shared_data.get("frame_id")
                    shared_data["idle"] = False
                    shared_data["process_new_frame"] = False
            
            if process_flag and local_frame is not None:
                all_target_boxes = []
                all_target_scores = []
                
                # 如果有ROI信息，先检测ROI区域
                if local_roi_info is not None:
                    roi_x, roi_y, roi_w, roi_h = local_roi_info
                    roi_frame = local_frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
                    
                    roi_boxes, roi_class_ids, roi_scores = detect_on_image(
                        roi_frame, offset=(roi_x, roi_y))
                    
                    for box, cid, score in zip(roi_boxes, roi_class_ids, roi_scores):
                        if cid >= target_class_id:
                            all_target_boxes.append(box)
                            all_target_scores.append(score)
                    
                # 如果ROI检测未找到目标，进行全图/切分检测
                if len(all_target_boxes) == 0:
                    # 先尝试全图检测
                    full_boxes, full_class_ids, full_scores = detect_on_image(local_frame)
                    
                    for box, cid, score in zip(full_boxes, full_class_ids, full_scores):
                        if cid >= target_class_id:
                            all_target_boxes.append(box)
                            all_target_scores.append(score)
                    
                    # 如果全图检测仍然失败，切分图像检测
                    if len(all_target_boxes) == 0:
                        tiles = create_overlapping_tiles(local_frame, overlap_ratio=0.2)
                        for tile_img, offset_x, offset_y in tiles:
                            tile_boxes, tile_class_ids, tile_scores = detect_on_image(
                                tile_img, offset=(offset_x, offset_y))
                            
                            for box, cid, score in zip(tile_boxes, tile_class_ids, tile_scores):
                                if cid >= target_class_id:
                                    all_target_boxes.append(box)
                                    all_target_scores.append(score)
                            if len(all_target_boxes) > 0:
                                break  # 一旦找到目标就停止切分检测
                
                # 选择置信度最高的检测结果
                best_box = None
                best_score = 0.0
                if len(all_target_boxes) > 0:
                    best_idx = np.argmax(all_target_scores)
                    best_box = all_target_boxes[best_idx]
                    best_score = all_target_scores[best_idx]
                    _dbg['count'] += 1
                    if _dbg['count'] % 30 == 0:
                        print(f"[yolo-debug] det#{_dbg['count']} box(x,y,w,h)={best_box} score={best_score:.3f}")
                
                # t1 = time.perf_counter()
                # print(f"YOLO processed in {(t1 - t0)*1000:.2f} ms")
                
                with shared_data["lock"]:
                    shared_data["new_detections"] = [best_box] if best_box else None
                    shared_data["processed_frame_id"] = local_frame_id
                    shared_data["detection_ready"] = True
                    shared_data["roi_info"] = None  # 清除ROI信息
                    shared_data["idle"] = True
            else:
                time.sleep(0.001)
    except Exception as e:
        print(f"Exception in TensorRT worker thread: {e}")
        import traceback
        traceback.print_exc()
        # 确保在异常情况下也重置共享状态，避免主线程死锁等待
        with shared_data["lock"]:
            shared_data["idle"] = True
            shared_data["process_new_frame"] = False
            shared_data["detection_ready"] = True  # 标记完成以避免主线程无限等待
            shared_data["new_detections"] = None
            shared_data["roi_info"] = None  # 清除ROI信息
            shared_data["trt_thread_dead"] = True  # 标记TRT线程已死亡
    finally:
        try:
            ctx.pop()
        except Exception as ctx_err:
            print(f"Error popping CUDA context: {ctx_err}")
        with shared_data["lock"]:
            shared_data["trt_thread_dead"] = True
        print("TensorRT worker thread finished.")

class AirSimTrackerNode(Node):
    def __init__(self):
        super().__init__('airsim_tracker_node')

        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()

        # --- ROS2参数声明 ---
        self.declare_parameter('trt_engine_path', 'drone_int8.engine')
        self.declare_parameter('target_class_id', 2)
        self.declare_parameter('yolo_conf_threshold', 0.4)
        self.declare_parameter('yolo_nms_threshold', 0.4)
        self.declare_parameter('yolo_interval', 5)
        self.declare_parameter('iou_reset_threshold', 0.3)
        self.declare_parameter('iou_calibrate_threshold', 0.6)
        self.declare_parameter('lost_max_count', 100)
        self.declare_parameter('show_video', True)
        self.declare_parameter('profile', True)  # 分阶段计时（每N帧一条摘要，替代逐帧 delta time 打印）
        self.declare_parameter('enable_gimbal', True)
        self.declare_parameter('capture_rate', 30.0)  # 图像请求正向限速(Hz); <=0 不限. 与 AirSim settings 的 CaptureFrameRate 对齐
        
        # --- 新增追踪器相关参数 ---
        self.declare_parameter('tracker_type', 'nanotrack')  # 运行时追踪器：NanoTrack（+ 可选灰度 DCF 融合）
        self.declare_parameter('nanotrack_backbone', 'nanotrack_backbone_fp32.engine')  # NanoTrack backbone engine
        self.declare_parameter('nanotrack_head', 'nanotrack_head_fp32.engine')  # NanoTrack head engine
        # --- DCF（灰度相关滤波）融合参数 ---
        self.declare_parameter('enable_dcf', True)  # 融合灰度 DCF，得到稳定低抖动的中心
        self.declare_parameter('dcf_fixed_template', True)  # True=仅初始化/重锚定时学习模板，跟踪时不更新（最稳定）
        self.declare_parameter('dcf_learning_rate', 0.01)  # DCF 在线学习率（仅 fixed_template=False 时生效）
        self.declare_parameter('dcf_lambda', 1e-4)  # DCF 滤波器正则化 λ，防止过拟合噪声
        self.declare_parameter('dcf_psr_thresh', 5.0)  # DCF 峰旁信噪比阈值，低于则重新锚定
        
        # --- 新增检测增强参数 ---
        self.declare_parameter('roi_scale_factor', 2.0)  # ROI区域扩展倍数
        self.declare_parameter('max_box_area_ratio', 0.8)  # 最大检测框面积比例
        self.declare_parameter('max_position_jump', 150.0)  # 最大位置跳变（像素）
        self.declare_parameter('max_size_jump_ratio', 2.0)  # 最大尺寸跳变比例

        # --- 获取参数 ---
        self.TRT_ENGINE_PATH = self.get_parameter('trt_engine_path').get_parameter_value().string_value
        self.TARGET_CLASS_ID = self.get_parameter('target_class_id').get_parameter_value().integer_value
        self.YOLO_CONF_THRESHOLD = self.get_parameter('yolo_conf_threshold').get_parameter_value().double_value
        self.YOLO_NMS_THRESHOLD = self.get_parameter('yolo_nms_threshold').get_parameter_value().double_value
        self.YOLO_INTERVAL = self.get_parameter('yolo_interval').get_parameter_value().integer_value
        self.IOU_RESET_THRESHOLD = self.get_parameter('iou_reset_threshold').get_parameter_value().double_value
        self.IOU_CALIBRATE_THRESHOLD = self.get_parameter('iou_calibrate_threshold').get_parameter_value().double_value
        self.LOST_MAX_COUNT = self.get_parameter('lost_max_count').get_parameter_value().integer_value
        self.SHOW_VIDEO = self.get_parameter('show_video').get_parameter_value().bool_value
        self.PROFILE = self.get_parameter('profile').get_parameter_value().bool_value
        self.ENABLE_GIMBAL = self.get_parameter('enable_gimbal').get_parameter_value().bool_value
        self.CAPTURE_RATE = float(self.get_parameter('capture_rate').get_parameter_value().double_value)

        # --- 获取追踪器参数 ---
        self.TRACKER_TYPE = self.get_parameter('tracker_type').get_parameter_value().string_value
        self.NANOTRACK_BACKBONE = self.get_parameter('nanotrack_backbone').get_parameter_value().string_value
        self.NANOTRACK_HEAD = self.get_parameter('nanotrack_head').get_parameter_value().string_value
        self.ENABLE_DCF = self.get_parameter('enable_dcf').get_parameter_value().bool_value
        self.DCF_FIXED_TEMPLATE = self.get_parameter('dcf_fixed_template').get_parameter_value().bool_value
        self.DCF_LEARNING_RATE = self.get_parameter('dcf_learning_rate').get_parameter_value().double_value
        self.DCF_LAMBDA = self.get_parameter('dcf_lambda').get_parameter_value().double_value
        self.DCF_PSR_THRESH = self.get_parameter('dcf_psr_thresh').get_parameter_value().double_value
        
        # --- 获取检测增强参数 ---
        self.ROI_SCALE_FACTOR = self.get_parameter('roi_scale_factor').get_parameter_value().double_value
        self.MAX_BOX_AREA_RATIO = self.get_parameter('max_box_area_ratio').get_parameter_value().double_value
        self.MAX_POSITION_JUMP = self.get_parameter('max_position_jump').get_parameter_value().double_value
        self.MAX_SIZE_JUMP_RATIO = self.get_parameter('max_size_jump_ratio').get_parameter_value().double_value
        
        # --- ROS2 发布者和工具 ---
        self.tracker_trigger_sub = self.create_subscription(Header, '/fpv/tracker_trigger', self.tracker_trigger_callback, 10)
        self.image_publisher = self.create_publisher(Image, '/airsim/image_raw', 10)
        self.detection_publisher = self.create_publisher(Detection2D, '/fpv/target_bbox', 10)
        self.status_text_publisher = self.create_publisher(StatusText, '/mavros/statustext/send', 10)
        self.tracker_state_publisher = self.create_publisher(Int8, '/fpv/tracker_state', 10)
        self.gimbal_publisher = self.create_publisher(Imu, '/fpv/gimbal', 10)
        # 订阅/fpv/odom话题获取无人机位姿
        self.odom_sub = self.create_subscription(Odometry, '/fpv/odom', self.odometry_callback, rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))
        self.odom_history = deque(maxlen=100)
        self.odom_lock = threading.Lock()

        # 添加相机参数用于卡尔曼滤波器 (defaults match IMM-UKF yaml + AirSim settings.json)
        self.declare_parameter('camera.fov_deg', 72.0)
        self.declare_parameter('camera.width_px', 1536)
        self.declare_parameter('camera.height_px', 960)
        self.fov = self.get_parameter("camera.fov_deg").get_parameter_value().double_value * np.pi / 180.0
        self.cam_width_px = self.get_parameter("camera.width_px").get_parameter_value().integer_value
        self.cam_height_px = self.get_parameter("camera.height_px").get_parameter_value().integer_value
        self.cam_focal_length = self.cam_width_px * 0.5 / np.tan(self.fov * 0.5)

        self.bridge = CvBridge()
        self.input_shape = (1, 3, 640, 640)  # 默认YOLO输入尺寸，需根据实际模型调整

        self.running = False
        self.client = None
        
        self.gimbal_thread = None
        
        # --- 云台历史姿态用于计算角速度 ---
        self.gimbal_prev_orientation = None  # (roll, pitch, yaw)
        self.gimbal_prev_time = None

        # --- 分阶段计时（替代逐帧 'delta time' 打印）---
        # rpc=simGetImages+decode, body=跟踪/检测主体, pub=图像序列化发布,
        # dt=真实帧间wall间隔, delta=legacy wall-simclock延迟（含 -0.05s 偏置）
        self._prof = {
            'rpc':   deque(maxlen=60),
            'body':  deque(maxlen=60),
            'pub':   deque(maxlen=60),
            'dt':    deque(maxlen=60),
            'delta': deque(maxlen=60),
        }
        self._prof_n = 0
        self._prof_prev_wall = None
        self._last_rpc_seconds = None
        self._gc_collect_frame = None  # 非 None 时启用确定性 GC（Part 3，按诊断结果启用）

        # --- 日志追踪器信息 ---
        self.get_logger().info(f"Using tracker type: {self.TRACKER_TYPE}")
        self.get_logger().info(f"Grayscale DCF fusion: {'enabled' if self.ENABLE_DCF else 'disabled'}")
    
    def tracker_trigger_callback(self, msg):
        """接收追踪器触发信号的回调函数"""
        if msg.frame_id == "OFF" and self.running:
            shared_data["exit_event"].set()
            self.work_thread.join()        
            self.trt_thread.join()
            if self.gimbal_thread:
                self.gimbal_thread.join()
                self.gimbal_thread = None
            
            shared_data["exit_event"].clear()
            self.running = False
            self.status_text_publisher.publish(StatusText(
                severity=StatusText.WARNING,
                text="Tracker Stopped."
            ))
            return
        if msg.frame_id == "ON" and not self.running:
            # 确保 exit_event 在启动新线程前已清除
            shared_data["exit_event"].clear()
            
            # 使用锁完全重置共享数据状态
            with shared_data["lock"]:
                shared_data["frame_to_process"] = None
                shared_data["new_detections"] = None
                shared_data["roi_info"] = None
                shared_data["process_new_frame"] = False
                shared_data["detection_ready"] = False
                shared_data["idle"] = True
                shared_data["trt_thread_dead"] = False
            # --- 初始化追踪器和状态变量 ---
            self.last_status_text_index = -1
            self.tracker = None
            self.kf = KalmanFilter(
                focal_length=self.cam_focal_length,
                img_center=(self.cam_width_px / 2, self.cam_height_px / 2)
            )
            self.tracker_initialized = False
            self.display_box = None
            self.previous_box = None  # 用于跳变检测
            self.frame_count = 0
            self.yolo_lost = 0
            self.no_detection_frames = 0  # 无检测信号帧计数
            self.yolo_jump_count = 0  # YOLO跳变连续计数
            self.frame_buffer = []  # 历史帧缓存
            self.frame_id_counter = 0

            # --- 启动 TensorRT 工作线程 ---
            self.trt_thread = threading.Thread(
                target=trt_worker,
                args=(self.TRT_ENGINE_PATH, self.YOLO_CONF_THRESHOLD, self.YOLO_NMS_THRESHOLD, 
                    self.TARGET_CLASS_ID, self.MAX_BOX_AREA_RATIO),
                daemon=True
            )
            self.trt_thread.start()

            # --- 启动云台控制线程 ---
            if self.ENABLE_GIMBAL:
                self.gimbal_thread = threading.Thread(target=self.gimbal_control_loop, daemon=True)
                self.gimbal_thread.start()

            # --- 主处理循环的计时器 ---
            self.work_thread = threading.Thread(target=self.process, daemon=True)
            self.work_thread.start()
            self.running = True
            self.status_text_publisher.publish(StatusText(
                severity=StatusText.WARNING,
                text="Tracker Started"
            ))

    def read_image_from_airsim(self, airsim_client, image_request):
        """从AirSim读取一帧图像"""
        _t_rpc0 = time.perf_counter() if self.PROFILE else None
        responses = airsim_client.simGetImages([image_request])
        response = responses[0]
        if response.image_data_uint8 and len(response.image_data_uint8) > 0:
            ts = response.time_stamp * 1e-9 - 0.05  # 转换为秒
            if not getattr(self, '_logged_airres', False):
                self._logged_airres = True
                self.get_logger().info(
                    f"AirSim frame resolution: {response.width}x{response.height} "
                    f"(camera.height_px={self.cam_height_px})")
            img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            if img1d.size == response.height * response.width:
                # 灰度单通道传输 (settings.json CaptureGrayscale): UE 侧已做 BT.601 luma,
                # 与原 BGR→GRAY→BGR 等价(复制灰度), 但 RPC 载荷省 2/3
                img_bgr = cv2.cvtColor(img1d.reshape(response.height, response.width), cv2.COLOR_GRAY2BGR)
            else:
                img_bgr = img1d.reshape(response.height, response.width, 3)
                img_bgr = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            if _t_rpc0 is not None:
                self._last_rpc_seconds = time.perf_counter() - _t_rpc0  # RPC + decode + cvtColor
            return img_bgr, ts
        if _t_rpc0 is not None:
            self._last_rpc_seconds = time.perf_counter() - _t_rpc0
        return None, 0.0
    
    def calculate_roi(self, box, img_shape, scale_factor=2.0, min_size=None):
        """计算ROI区域
        Args:
            box: (x, y, w, h)
            img_shape: (height, width)
            scale_factor: ROI扩展倍数
            min_size: 最小ROI尺寸 (min_w, min_h)
        Returns:
            (roi_x, roi_y, roi_w, roi_h)
        """
        x, y, w, h = box
        img_h, img_w = img_shape[:2]
        
        # 计算中心点
        cx, cy = x + w / 2, y + h / 2
        
        # 扩展ROI
        roi_w = int(w * scale_factor)
        roi_h = int(h * scale_factor)
        
        # 确保ROI不小于最小尺寸
        if min_size is not None:
            min_w, min_h = min_size
            roi_w = max(roi_w, min_w)
            roi_h = max(roi_h, min_h)
        
        # 计算ROI左上角坐标
        roi_x = int(cx - roi_w / 2)
        roi_y = int(cy - roi_h / 2)
        
        # 确保ROI在图像范围内
        roi_x = max(0, min(roi_x, img_w - roi_w))
        roi_y = max(0, min(roi_y, img_h - roi_h))
        roi_w = min(roi_w, img_w - roi_x)
        roi_h = min(roi_h, img_h - roi_y)
        
        return (roi_x, roi_y, roi_w, roi_h)
    
    def is_box_jump(self, prev_box, curr_box, max_pos_jump, max_size_ratio):
        """检测边界框是否发生跳变
        Args:
            prev_box: 前一帧的框 (x, y, w, h)
            curr_box: 当前帧的框 (x, y, w, h)
            max_pos_jump: 最大位置跳变（像素）
            max_size_ratio: 最大尺寸跳变比例
        Returns:
            True if jump detected
        """
        if prev_box is None or curr_box is None:
            return False
        
        prev_x, prev_y, prev_w, prev_h = prev_box
        curr_x, curr_y, curr_w, curr_h = curr_box
        
        # 计算中心点距离
        prev_cx, prev_cy = prev_x + prev_w / 2, prev_y + prev_h / 2
        curr_cx, curr_cy = curr_x + curr_w / 2, curr_y + curr_h / 2
        distance = np.sqrt((curr_cx - prev_cx)**2 + (curr_cy - prev_cy)**2)
        
        # 计算尺寸变化比例
        size_ratio_w = curr_w / prev_w if prev_w > 0 else 1.0
        size_ratio_h = curr_h / prev_h if prev_h > 0 else 1.0
        
        # 检测跳变
        pos_jump = distance > max_pos_jump
        size_jump = (size_ratio_w > max_size_ratio or size_ratio_w < 1.0/max_size_ratio or
                     size_ratio_h > max_size_ratio or size_ratio_h < 1.0/max_size_ratio)
        
        return pos_jump or size_jump

    def get_active_tracker_type(self):
        return getattr(self.tracker, 'tracker_type', self.TRACKER_TYPE)

    def initialize_tracker_from_box(self, frame, box):
        requested_type = self.TRACKER_TYPE.lower()
        can_reuse_nanotrack = (
            requested_type == 'nanotrack' and
            self.tracker is not None and
            getattr(self.tracker, 'tracker_type', None) == 'nanotrack'
        )

        if not can_reuse_nanotrack:
            self.tracker = TrackerWrapper(
                nanotrack_backbone=self.NANOTRACK_BACKBONE,
                nanotrack_head=self.NANOTRACK_HEAD,
                enable_dcf=self.ENABLE_DCF,
                dcf_fixed_template=self.DCF_FIXED_TEMPLATE,
                dcf_learning_rate=self.DCF_LEARNING_RATE,
                dcf_lambda=self.DCF_LAMBDA,
                dcf_psr_thresh=self.DCF_PSR_THRESH
            )

        tracker = self.tracker
        if tracker is None:
            self.tracker_initialized = False
            return False

        if tracker.initialize(frame, box):
            box_tuple = tuple(map(int, box))
            self.display_box = box_tuple
            self.previous_box = box_tuple
            self.tracker_initialized = True
            return True

        self.tracker_initialized = False
        return False

    def catchup_tracker(self, historical_frame, catchup_frames, yolo_box):
        """用历史帧初始化并对后续帧进行前向追踪以追平进度"""
        if self.initialize_tracker_from_box(historical_frame, yolo_box):
            for f in catchup_frames:
                ok, t_box = self.tracker.update(f)
                if ok and t_box is not None:
                    t_box_tuple = tuple(map(int, t_box))
                    self.display_box = t_box_tuple
                    self.previous_box = self.display_box
            return True
        return False

    def quat2rot_from_ned2enu(self, q_ned):
        """
        Converts a quaternion (or array of quaternions) from NED to ENU.
        Assumes layout: [x, y, z, w]
        """
        # Ensure input is a numpy array
        q_ned = np.asarray(q_ned)
        r_ned = R.from_quat(q_ned)
        
        # R_N_E is the rotation from NED world to ENU world: 
        # x_enu = y_ned, y_enu = x_ned, z_enu = -z_ned
        r_N_E = R.from_matrix(np.array([
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, -1]
        ]))
        
        # r_Bn_Be is the rotation from NED body frame to ENU body frame:
        # x_enu_body = x_ned_body, y_enu_body = -y_ned_body, z_enu_body = -z_ned_body
        r_Bn_Be = R.from_matrix(np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1]
        ]))
        
        r_enu = r_N_E * r_ned * r_Bn_Be
        return r_enu

    def odometry_callback(self, msg):
        """处理里程计信息，计算相机旋转矩阵"""
        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w

        # odom 对应的时间戳
        # ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        # if ts < 1.0: # 如果 odom 没时间戳，用当前时间
        #     ts = self.get_clock().now().nanoseconds / 1e9
        
        ts = self.get_clock().now().nanoseconds / 1e9

        if self.client is None:
            return
        info = self.client.simGetCameraInfo("0", "Copter")  # Ensure camera exists

        # quat for [x, y, z, w] order
        q_ned = np.array([info.pose.orientation.x_val, info.pose.orientation.y_val, info.pose.orientation.z_val, info.pose.orientation.w_val])
        r_enu = self.quat2rot_from_ned2enu(q_ned)
        
        # current_pos = np.array([info.pose.position.y_val, info.pose.position.x_val, -info.pose.position.z_val])
        R_cam = r_enu.as_matrix()
        
        # # 获取相机的 R_cam
        # # 因为云台补偿了 pitch 和 roll，相机世界朝向只与无人机 yaw 相关
        # r = R.from_quat([qx, qy, qz, qw])
        # euler = r.as_euler('ZYX') # Yaw, Pitch, Roll
        # yaw = euler[0]
        
        # # 构建相机相对于世界(ENU)的旋转矩阵 (Pitch=0, Roll=0)
        # R_cam = R.from_euler('ZYX', [yaw, 0.0, 0.0]).as_matrix()
            
        with self.odom_lock:
            self.odom_history.append((ts, R_cam))

    def process(self):
        # Initialize CUDA context for this thread if using NanoTrack
        if self.TRACKER_TYPE == 'nanotrack':
            cuda.init()
            self.cuda_device = cuda.Device(0)
            self.cuda_ctx = self.cuda_device.make_context()
            print("CUDA context initialized for process thread")
        
        try:
            airsim_client = airsim.MultirotorClient()
            airsim_client.confirmConnection()
            self.get_logger().info("Successfully connected to AirSim.")
            image_request = airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
            # 正向限速: 拿到真帧后按 capture_rate 的周期对齐 deadline 再发下一次请求.
            # 引擎侧已按需生产(无需求不渲染), 此处节奏即实际采集/场景渲染节奏;
            # deadline 锚定真帧到达, 无漂移. <=0 表示不限速(退回旧行为).
            period = 1.0 / self.CAPTURE_RATE if self.CAPTURE_RATE > 0 else 0.0
            next_due = time.perf_counter()
            while not shared_data["exit_event"].is_set():
                got_frame = self.process_frame_callback(airsim_client, image_request)
                if got_frame and period > 0.0:
                    next_due = max(next_due + period, time.perf_counter())
                    delay = next_due - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                elif not got_frame:
                    time.sleep(0.005)  # 自适应让步: 仅空轮询后睡(节流空转RPC);
                                       # 拿到真帧立即进入 deadline 节奏, 避免高帧率突发期漏帧
        finally:
            # Clean up CUDA context
            if self.TRACKER_TYPE == 'nanotrack' and hasattr(self, 'cuda_ctx'):
                self.cuda_ctx.pop()
                print("CUDA context cleaned up for process thread")

    def _level_pitch_orientation(self, q):
        """Camera orientation (NED/FRD, world frame) equal to `q` (cosysairsim Quaternionr)
        with elevation (pitch) leveled to 0, while preserving heading (yaw) and bank (roll).

        Correct replacement for ``euler_to_quaternion(roll, 0, yaw)``. AirSim's Euler angles use
        intrinsic ZYX (RPY) order, so the roll/yaw returned by ``quaternion_to_euler_angles`` are
        contaminated by pitch; feeding them back with the middle term zeroed over-applies the bank
        once pitch is non-trivial. We avoid the decomposition and read heading + bank straight from
        the body forward/right vectors (which are independent of the pitch rotation), then rebuild
        ``q_z(heading) * q_x(bank)``.
        """
        w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
        # Body +X (forward) and +Y (right) in world frame (R columns, scalar-first quaternion)
        fx = 1.0 - 2.0 * (y * y + z * z)
        fy = 2.0 * (x * y + w * z)
        fz = 2.0 * (x * z - w * y)
        rx = 2.0 * (x * y - w * z)
        ry = 1.0 - 2.0 * (x * x + z * z)
        rz = 2.0 * (y * z + w * x)

        # Heading from the horizontal forward; leveling = dropping the NED-Z (vertical) component.
        horiz = math.sqrt(fx * fx + fy * fy)
        if horiz < 1e-6:
            # Vehicle pointing straight up/down: heading is undefined from the forward vector.
            # Keep the last good orientation, or fall back to the (also singular) euler path.
            prev = getattr(self, "_gimbal_level_prev", None)
            if prev is not None:
                return prev
            r, _, yaw = airsim.quaternion_to_euler_angles(q)
            out = airsim.euler_to_quaternion(r, 0.0, yaw)
            self._gimbal_level_prev = out
            return out

        heading = math.atan2(fy, fx)
        F = (fx / horiz, fy / horiz, 0.0)            # leveled forward (unit, horizontal)

        # Bank = signed angle about F from the level-right reference to the vehicle's right vector
        # projected onto the plane perpendicular to F. Level right in NED (right-handed) = F x up,
        # up_world = (0, 0, -1), so F x up = (-Fy, Fx, 0).
        d = rx * F[0] + ry * F[1] + rz * F[2]
        rvn = math.sqrt((rx - d * F[0]) ** 2 + (ry - d * F[1]) ** 2 + (rz - d * F[2]) ** 2) or 1.0
        rvp = ((rx - d * F[0]) / rvn, (ry - d * F[1]) / rvn, (rz - d * F[2]) / rvn)
        rr = (-F[1], F[0], 0.0)
        cross = (rr[1] * rvp[2] - rr[2] * rvp[1],
                 rr[2] * rvp[0] - rr[0] * rvp[2],
                 rr[0] * rvp[1] - rr[1] * rvp[0])
        bank = math.atan2(cross[0] * F[0] + cross[1] * F[1] + cross[2] * F[2],
                          rr[0] * rvp[0] + rr[1] * rvp[1] + rr[2] * rvp[2])

        out = airsim.euler_to_quaternion(bank, 0.0, heading)
        self._gimbal_level_prev = out
        return out

    def gimbal_control_loop(self):
        """Gimbal control thread to decouple camera pose updates from image processing"""
        gimbal_client = airsim.MultirotorClient()
        try:
            gimbal_client.confirmConnection()
            interceptor_name = "Copter"
            
            while not shared_data["exit_event"].is_set():
                # Gimbal control to keep AirSim camera pointing forward
                try:
                    # Use ROS time (which maps to sim time if use_sim_time=true) for calculating physics derivatives!
                    # Do NOT use time.perf_counter() because wall clock time has no relation to AirSim frames.
                    current_time = self.get_clock().now().nanoseconds / 1e9
                    # Calculate camera orientation to keep horizon level
                    # Camera pose is RELATIVE to the vehicle body
                    # To keep camera level, compensate for vehicle roll and pitch
                    vehicle_pose = gimbal_client.simGetVehiclePose(interceptor_name)
                    # Single-axis pitch gimbal: hold camera elevation (pitch) level while the
                    # camera follows vehicle heading (yaw) and bank (roll).
                    # NOTE: cannot just do euler_to_quaternion(roll, 0, yaw). AirSim Euler angles
                    # use intrinsic ZYX (RPY) order, so the roll/yaw from quaternion_to_euler_angles
                    # are coupled to pitch; re-applying them with pitch=0 over-banks the camera at
                    # high pitch (e.g. true bank 8 deg can come out as 25 deg). Instead read
                    # heading and bank straight from the forward/right vectors (pitch-independent)
                    # and rebuild q_z(heading) * q_x(bank) with zero pitch.
                    camera_orientation = self._level_pitch_orientation(vehicle_pose.orientation)
                    # delta is relative offset in vehicle body frame (NED: X=forward, Y=right, Z=down)
                    delta = airsim.Vector3r(0.3, 0.0, -0.2)  # forward 0.3m, up 0.2m
                    gimbal_client.simSetCameraPose("0", airsim.Pose(delta, camera_orientation), interceptor_name)
                    
                    info = gimbal_client.simGetCameraInfo("0", interceptor_name)  # Ensure camera exists
                    # Get camera orientation euler angles in NED convention from AirSim
                    cam_roll_ned, cam_pitch_ned, cam_yaw_ned = airsim.quaternion_to_euler_angles(info.pose.orientation)
                    
                    gimbal_imu = Imu()
                    gimbal_imu.header.stamp = self.get_clock().now().to_msg()
                    gimbal_imu.header.frame_id = "gimbal"
                    
                    # Convert orientation quaternion from NED to ENU (ROS2 REP-103)
                    # q_enu = q_ned2enu * q_ned * q_frd2flu^(-1)
                    # where q_ned2enu = (0, 1/√2, 1/√2, 0), q_frd2flu^(-1) = (0, -1, 0, 0)
                    # Result: q_enu = ((w+z)/√2, (x+y)/√2, (x-y)/√2, (w-z)/√2)
                    qw = info.pose.orientation.w_val
                    qx = info.pose.orientation.x_val
                    qy = info.pose.orientation.y_val
                    qz = info.pose.orientation.z_val
                    s = 1.0 / math.sqrt(2.0)
                    gimbal_imu.orientation.w = s * (qw + qz)
                    gimbal_imu.orientation.x = s * (qx + qy)
                    gimbal_imu.orientation.y = s * (qx - qy)
                    gimbal_imu.orientation.z = s * (qw - qz)

                    # Relative orientation (camera w.r.t. vehicle) in NED/FRD
                    # Compute q_rel = q_vehicle_conjugate * q_camera directly
                    # (avoids Quaternionr.rotate() which has a buggy strict float == 1 length check)
                    vq = vehicle_pose.orientation
                    cq = info.pose.orientation
                    # For unit quaternion, inverse ≈ conjugate: q* = (-x, -y, -z, w)
                    vq_conj = airsim.Quaternionr(x_val=-vq.x_val, y_val=-vq.y_val, z_val=-vq.z_val, w_val=vq.w_val)
                    relative_quaternion = vq_conj * cq
                    # Debug: log quaternion lengths if they deviate from 1.0
                    vq_len = math.sqrt(vq.w_val**2 + vq.x_val**2 + vq.y_val**2 + vq.z_val**2)
                    cq_len = math.sqrt(cq.w_val**2 + cq.x_val**2 + cq.y_val**2 + cq.z_val**2)
                    if abs(vq_len - 1.0) > 0.01 or abs(cq_len - 1.0) > 0.01:
                        print(f"[gimbal] WARNING quaternion not unit: vehicle_len={vq_len:.6f}, camera_len={cq_len:.6f}")
                    rel_roll_ned, rel_pitch_ned, rel_yaw_ned = airsim.quaternion_to_euler_angles(relative_quaternion)
                    # Convert relative orientation from FRD to FLU convention
                    # FRD→FLU: roll stays, pitch negates, yaw negates
                    gimbal_imu.orientation_covariance[0] = rel_roll_ned       # roll: same sign
                    gimbal_imu.orientation_covariance[1] = -rel_pitch_ned     # pitch: negated
                    gimbal_imu.orientation_covariance[2] = -rel_yaw_ned       # yaw: negated

                    # Calculate angular velocity in FLU body frame from quaternion history
                    if self.gimbal_prev_orientation is not None and self.gimbal_prev_time is not None:
                        dt = current_time - self.gimbal_prev_time
                        if dt > 0.001:  # Avoid division by very small dt
                            pw, px, py, pz = self.gimbal_prev_orientation
                            
                            # q_delta = q_prev_inv * q_curr
                            # Calculates rotation in the FRD body frame
                            dw = pw*qw + px*qx + py*qy + pz*qz
                            dx = pw*qx - px*qw - py*qz + pz*qy
                            dy = pw*qy + px*qz - py*qw - pz*qx
                            dz = pw*qz - px*qy + py*qx - pz*qw
                            
                            # Shortest path
                            if dw < 0:
                                dw, dx, dy, dz = -dw, -dx, -dy, -dz
                                
                            dw = max(-1.0, min(1.0, dw))
                            angle = 2.0 * math.acos(dw)
                            norm = math.sqrt(dx*dx + dy*dy + dz*dz)
                            
                            if norm > 1e-6:
                                wx = (dx / norm) * angle / dt
                                wy = (dy / norm) * angle / dt
                                wz = (dz / norm) * angle / dt
                                
                                # Convert angular velocity from FRD to FLU body frame
                                # FRD→FLU: x(Forward) same, y(Right→Left) negate, z(Down→Up) negate
                                gimbal_imu.angular_velocity.x = wx
                                gimbal_imu.angular_velocity.y = -wy
                                gimbal_imu.angular_velocity.z = -wz
                                
                                # CRITICAL: Only update prev when pose actually changed!
                                # This prevents 400Hz/100Hz aliasing: when AirSim hasn't ticked,
                                # the quaternion is identical, so we keep the OLD prev_time.
                                # When the pose finally changes, dt correctly spans the full
                                # physics interval, giving accurate angular velocity.
                                self.gimbal_prev_orientation = (qw, qx, qy, qz)
                                self.gimbal_prev_time = current_time
                                self.gimbal_publisher.publish(gimbal_imu)
                            # else: pose unchanged, skip this frame entirely
                    else:
                        # First frame: initialize history, publish with zero angular velocity
                        self.gimbal_prev_orientation = (qw, qx, qy, qz)
                        self.gimbal_prev_time = current_time
                        self.gimbal_publisher.publish(gimbal_imu)
                    
                    
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    self.get_logger().error(f"Error in gimbal control loop: {e}")
                    time.sleep(1)
                
                time.sleep(0.01) # ~100Hz 更新率（发布仍按姿态变化触发；原 400Hz/0.0025 过密，与 simGetImages 争抢 AirSim 游戏线程）
        except Exception as e:
            self.get_logger().error(f"Gimbal thread crashed: {e}")
        finally:
            # Reset history on exit
            self.gimbal_prev_orientation = None
            self.gimbal_prev_time = None
            # Explicitly cleanup client
            gimbal_client = None

    def process_frame_callback(self, airsim_client, image_request):
        """主回调函数，处理每一帧"""
        _now = time.perf_counter()
        if self.PROFILE and self._prof_prev_wall is not None:
            self._prof['dt'].append((_now - self._prof_prev_wall) * 1000.0)  # 真实帧间wall间隔(ms)
        self._prof_prev_wall = _now
        # 可选：确定性 GC（仅 _gc_collect_frame 非 None 时启用；每 300 帧收集，避免非确定性 gen-2 停顿）
        if self._gc_collect_frame is not None:
            self._gc_collect_frame += 1
            if self._gc_collect_frame % 300 == 0:
                gc.collect()

        frame, frame_ts = self.read_image_from_airsim(airsim_client, image_request)
        if frame is None:
            return False

        # 防止重复帧或时间倒退导致卡尔曼滤波协方差坍缩
        if hasattr(self, 'last_frame_ts') and frame_ts <= self.last_frame_ts:
            return False
        self.last_frame_ts = frame_ts

        # Gimbal control moved to separate thread (gimbal_control_loop)

        _t_body0 = time.perf_counter() if self.PROFILE else None
        t0 = time.perf_counter()
        status_text_index = -1 # Unknown
        self.frame_count += 1
        # frame 已是 read_image_from_airsim 返回的全新分配（cvtColor 输出）；本帧之后 frame
        # 仅用于 .shape，绘制目标为 processed_frame，tracker 读取不改写，trt 交接独立 copy。
        # 故这里的 frame.copy() 纯属浪费 ~4.4MB/帧，去掉。
        processed_frame = frame
        
        self.frame_id_counter += 1
        current_frame_id = self.frame_id_counter
        
        current_stamp = self.get_clock().now().to_msg()
        current_stamp.sec = int(frame_ts)
        current_stamp.nanosec = int((frame_ts - int(frame_ts)) * 1e9)

        # 获取当前和历史的 R_cam
        R_cam_at_frame = np.eye(3)
        current_R_cam = np.eye(3)
        with self.odom_lock:
            if len(self.odom_history) > 0:
                idx = np.argmin([abs(frame_ts - s[0]) for s in self.odom_history])
                R_cam_at_frame = self.odom_history[idx][1]
                current_R_cam = self.odom_history[-1][1]
        
        # 提前获取卡尔曼滤波的预测框，用于本帧的跳变检测和ROI生成
        kf_pred_box_c = self.kf.predict_only(frame_ts, R_cam_at_frame)

        # 维护缓存队列 (保存最新30帧)
        self.frame_buffer.append({
            'frame_id': current_frame_id,
            'frame': processed_frame.copy(),
            'tracker_box': self.display_box,
            'kf_pred_box': kf_pred_box_c,
            'stamp': current_stamp
        })
        if len(self.frame_buffer) > 30:
            self.frame_buffer.pop(0)

        # 0. 检查TRT线程健康状态
        trt_dead = False
        with shared_data["lock"]:
            trt_dead = shared_data.get("trt_thread_dead", False)
        
        if trt_dead or (hasattr(self, 'trt_thread') and not self.trt_thread.is_alive()):
            self.get_logger().error("TRT worker thread died! Restarting...")
            with shared_data["lock"]:
                shared_data["trt_thread_dead"] = False
                shared_data["idle"] = True
                shared_data["process_new_frame"] = False
                shared_data["detection_ready"] = False
            self.trt_thread = threading.Thread(
                target=trt_worker,
                args=(self.TRT_ENGINE_PATH, self.YOLO_CONF_THRESHOLD, self.YOLO_NMS_THRESHOLD,
                    self.TARGET_CLASS_ID, self.MAX_BOX_AREA_RATIO),
                daemon=True
            )
            self.trt_thread.start()
            self.get_logger().info("TRT worker thread restarted.")

        # 1. 如果追踪器未初始化，则进行目标检测（全图->切分）
        measurement_updated = False  # 在所有分支中初始化
        kf_needs_reset = False       # 标志：是否发生了位置跳变需要重置KF
        if not self.tracker_initialized:
            display_info, color = "Detecting...", (255, 255, 0)
            status_text_index = 0 # Detecting
            # 双重检查：把 ~4.4MB 的 processed_frame.copy() 移到锁外，缩短临界区
            # （trt_worker 在同一把锁上自旋 :351-356）。ROI 计算不依赖共享状态，一并外提。
            with shared_data["lock"]:
                _trt_busy = shared_data["process_new_frame"]
            if not _trt_busy:
                _frame_for_trt = processed_frame.copy()
                _roi = None
                # 即使追踪器未初始化，如果有KF预测，也可以用作ROI！
                if kf_pred_box_c is not None:
                    min_size = (self.input_shape[3] // 2, self.input_shape[2] // 2)
                    _roi = self.calculate_roi(kf_pred_box_c, frame.shape,
                                              self.ROI_SCALE_FACTOR * 1.5, min_size)
                with shared_data["lock"]:
                    if not shared_data["process_new_frame"]:  # 锁内再确认（trt 可能刚变忙）
                        shared_data["frame_to_process"] = _frame_for_trt
                        shared_data["frame_id"] = current_frame_id
                        shared_data["roi_info"] = _roi
                        shared_data["process_new_frame"] = True

            yolo_frame_id = None
            with shared_data["lock"]:
                if shared_data["detection_ready"]:
                    detections = shared_data["new_detections"]
                    yolo_frame_id = shared_data.get("processed_frame_id")
                    shared_data["detection_ready"] = False  # 总是重置标志，即使没有检测结果
                    
                    if detections and len(detections) > 0:
                        yolo_box = detections[0]
                    else:
                        yolo_box = None
                        
                    if yolo_box is not None:
                        # 找到历史帧进行补帧初始化
                        historical_frame = None
                        catchup_frames = []
                        for i, item in enumerate(self.frame_buffer):
                            if item['frame_id'] == yolo_frame_id:
                                historical_frame = item['frame']
                                catchup_frames = [f['frame'] for f in self.frame_buffer[i+1:]]
                                break
                        
                        if historical_frame is not None:
                            if self.catchup_tracker(historical_frame, catchup_frames, yolo_box):
                                self.yolo_lost = 0
                                self.tracker_initialized = True
                                kf_needs_reset = True
                                self.get_logger().info(f"Tracker initialized with {self.get_active_tracker_type()} at: {yolo_box} and caught up {len(catchup_frames)} frames")
                                status_text_index = 1 # Target found
                            else:
                                self.get_logger().error(f"Failed to initialize {self.get_active_tracker_type()} tracker")
                                self.tracker = None
        # 2. 如果追踪器已初始化，则进行追踪（ROI优先）
        else:
            ok = False  # 初始化ok变量，防止后续引用未定义
            measurement_updated = False  # 标志：本帧是否产生了有效的新测量
            if self.tracker is not None:
                ok, tracker_box = self.tracker.update(processed_frame)

                if ok and tracker_box is not None:
                    # 检测跳变，将 tracker_box 与 KF 预测位置对比
                    tracker_box_tuple = tuple(map(int, tracker_box))
                    
                    jump_from_kf = True
                    if kf_pred_box_c is not None:
                        jump_from_kf = self.is_box_jump(kf_pred_box_c, tracker_box_tuple, 
                                           self.MAX_POSITION_JUMP, self.MAX_SIZE_JUMP_RATIO)
                    
                    jump_from_prev = True
                    if self.previous_box is not None:
                        jump_from_prev = self.is_box_jump(self.previous_box, tracker_box_tuple, 
                                           self.MAX_POSITION_JUMP, self.MAX_SIZE_JUMP_RATIO)
                    
                    # 只有当跟踪框既偏离了预测位置，又偏离了上一帧位置时，才判定为跳变失效
                    if jump_from_kf and jump_from_prev:
                        self.get_logger().warn(f"Box jump detected! prev={self.previous_box}, curr={tracker_box_tuple}")
                        self.jump_counter = getattr(self, 'jump_counter', 0) + 1
                        
                        # 连续3次跳变才重置，否则使用卡尔曼滤波器预测
                        if self.jump_counter >= 3:
                            self.get_logger().warn("Persistent jump, re-initializing tracker...")
                            self.tracker_initialized = False
                            self.display_box = None
                            self.previous_box = None
                            self.jump_counter = 0
                            return True  # 消费了真帧(用于判定跳变), 立即继续拉下一帧
                        else:
                            # 跳变抑制：不喂给KF，不更新display_box
                            self.get_logger().info(f"Using KF prediction instead of jumped bbox (counter={self.jump_counter})")
                            display_info, color = "KF Predict (Jump)", (0, 165, 255)
                            # measurement_updated 保持 False
                    else:
                        self.jump_counter = 0  # 重置跳变计数
                        self.display_box = tracker_box_tuple
                        self.previous_box = tracker_box_tuple
                        # 保存原始 float 的追踪结果，避免整数截断引入量化噪声
                        self._raw_tracker_box = tuple(tracker_box)  # (x, y, w, h) float
                        measurement_updated = True  # 有效新测量
                        display_info, color = f"Tracking ({self.tracker.tracker_type})", (0, 255, 0)
                else:
                    # 追踪丢失，不喂给KF
                    display_info, color = "Predicting", (0, 165, 255)
                status_text_index = 2 # Tracking
            else:
                display_info, color = "No Tracker", (255, 0, 0)

            # 定期运行YOLO进行校准或重置（ROI优先）
            if self.frame_count % self.YOLO_INTERVAL == 0:
                # 双重检查：copy + ROI 移到锁外，缩短临界区（trt_worker 自旋同一把锁）
                with shared_data["lock"]:
                    _trt_busy = shared_data["process_new_frame"]
                if not _trt_busy:
                    _frame_for_trt = processed_frame.copy()
                    # 计算ROI区域
                    min_size = (self.input_shape[3] // 2, self.input_shape[2] // 2)  # 最小为模型输入的一半
                    roi_base_box = kf_pred_box_c if kf_pred_box_c is not None else self.display_box
                    if roi_base_box is not None:
                        _roi = self.calculate_roi(roi_base_box, frame.shape,
                                                  self.ROI_SCALE_FACTOR, min_size)
                    else:
                        _roi = None
                    with shared_data["lock"]:
                        if not shared_data["process_new_frame"]:  # 锁内再确认
                            shared_data["frame_to_process"] = _frame_for_trt
                            shared_data["frame_id"] = current_frame_id
                            shared_data["roi_info"] = _roi
                            shared_data["process_new_frame"] = True
            
            # 检查YOLO检测结果
            yolo_detections = None
            yolo_frame_id = None
            detection_was_ready = False
            with shared_data["lock"]:
                if shared_data["detection_ready"]:
                    detection_was_ready = True
                    yolo_detections = shared_data["new_detections"]
                    yolo_frame_id = shared_data.get("processed_frame_id")
                    shared_data["detection_ready"] = False  # 总是重置标志

            if detection_was_ready:
                self.no_detection_frames = 0  # 收到检测信号，重置无信号计数
                if yolo_detections and len(yolo_detections) > 0:
                    self.yolo_lost = 0
                    best_match_box = yolo_detections[0]  # 已经是最高置信度的结果
                else:
                    best_match_box = None
                
                if best_match_box:
                    # 获取历史帧对应的tracker_box以计算正确的IOU
                    historical_frame = None
                    historical_tracker_box = None
                    historical_kf_pred_box = None
                    catchup_frames = []
                    for i, item in enumerate(self.frame_buffer):
                        if item['frame_id'] == yolo_frame_id:
                            historical_frame = item['frame']
                            historical_tracker_box = item['tracker_box']
                            historical_kf_pred_box = item.get('kf_pred_box')
                            catchup_frames = [f['frame'] for f in self.frame_buffer[i+1:]]
                            break
                    
                    # 用历史框计算IOU，如果没找到则回退用当前框
                    current_iou = 0.0
                    ref_box_for_iou = historical_tracker_box if historical_tracker_box is not None else self.display_box
                    if ref_box_for_iou is not None:
                        current_iou = iou(ref_box_for_iou, best_match_box)
                    
                    # 检查YOLO检测结果是否有严重跳变（可能检测到了其他物体）
                    ref_box_for_jump_kf = historical_kf_pred_box
                    ref_box_for_jump_prev = historical_tracker_box if historical_tracker_box is not None else self.previous_box
                    
                    yolo_jump_kf = True
                    if ref_box_for_jump_kf is not None:
                        yolo_jump_kf = self.is_box_jump(ref_box_for_jump_kf, tuple(best_match_box),
                                                      self.MAX_POSITION_JUMP, self.MAX_SIZE_JUMP_RATIO)
                                                      
                    yolo_jump_prev = True
                    if ref_box_for_jump_prev is not None:
                        yolo_jump_prev = self.is_box_jump(ref_box_for_jump_prev, tuple(best_match_box),
                                                      self.MAX_POSITION_JUMP, self.MAX_SIZE_JUMP_RATIO)
                                                      
                    yolo_jump = yolo_jump_kf and yolo_jump_prev
                    
                    if yolo_jump and current_iou < self.IOU_CALIBRATE_THRESHOLD:
                        self.yolo_jump_count += 1
                        self.get_logger().warn(
                            f"YOLO detection jump ({self.yolo_jump_count})! "
                            f"IOU={current_iou:.2f}, prev={ref_box_for_jump_prev}, yolo={best_match_box}")
                        # 连续多次"跳变"说明目标确实移动了，应该接受新检测
                        if self.yolo_jump_count >= 3:
                            self.get_logger().info("Accepting jumped YOLO detection after consecutive jumps")
                            if historical_frame is not None:
                                if self.catchup_tracker(historical_frame, catchup_frames, best_match_box):
                                    display_info, color = f"Re-initialized (jump accept)", (0, 255, 255)
                                    kf_needs_reset = True
                            self.yolo_jump_count = 0
                    elif not ok or current_iou < self.IOU_RESET_THRESHOLD:
                        self.yolo_jump_count = 0  # 正常检测，重置跳变计数
                        # 重新初始化追踪器；NanoTrack会复用已加载的TensorRT引擎
                        if historical_frame is not None:
                            if self.catchup_tracker(historical_frame, catchup_frames, best_match_box):
                                display_info, color = f"Re-initialized ({self.get_active_tracker_type()})", (0, 255, 255)
                                kf_needs_reset = True
                            else:
                                self.get_logger().error("Failed to re-initialize tracker")
                    # 如果IOU足够高，不需要覆盖当前追踪框，避免引入滞后
                    elif current_iou > self.IOU_CALIBRATE_THRESHOLD:
                        self.yolo_jump_count = 0  # 正常校准，重置跳变计数
                        display_info, color = "YOLO Confirmed", (255, 0, 0)
                    else:
                        self.yolo_jump_count = 0
                else:  # 如果YOLO没有检测到目标 (best_match_box is None)
                    self.yolo_jump_count = 0
                    self.yolo_lost += 1
                    self.get_logger().info(f"YOLO detection failed, lost count: {self.yolo_lost}/{self.LOST_MAX_COUNT}")
                    if self.yolo_lost >= self.LOST_MAX_COUNT:
                        self.tracker_initialized = False
                        self.display_box = None
                        self.previous_box = None
                        self.get_logger().warn("Target lost. Re-initializing detection.")
                        status_text_index = 3 # Target lost
            else:
                # 没有收到detection_ready信号，累加无信号计数
                self.no_detection_frames += 1
                # 如果长时间没有收到任何YOLO检测信号（TRT线程可能卡死），强制重置
                no_detect_limit = self.LOST_MAX_COUNT * self.YOLO_INTERVAL * 3
                if self.no_detection_frames > no_detect_limit:
                    self.get_logger().warn(
                        f"No YOLO detection signal for {self.no_detection_frames} frames "
                        f"(limit={no_detect_limit}), forcing tracker reset...")
                    self.tracker_initialized = False
                    self.display_box = None
                    self.previous_box = None
                    self.no_detection_frames = 0
        # 更新当前帧在缓存中的tracker_box，以备未来YOLO参考
        if len(self.frame_buffer) > 0:
            self.frame_buffer[-1]['tracker_box'] = self.display_box

        # t1 = time.perf_counter()
        # print(f"Frame processed in {(t1 - t0)*1000:.2f} ms")
        # 3. 更新卡尔曼滤波，绘制信息并发布
        realtime_box = None
        if self.display_box:
            cv2.rectangle(processed_frame, self.display_box, color, 2, 1)

            # R_cam 已经在开始时获取过了
            
            # 如果追踪器刚被 YOLO 强行拉回（发生跳变或重新初始化），则重置 KF 以清空错误的旧速度
            if kf_needs_reset:
                rx, ry, rw, rh = self.display_box
                cx = rx + rw / 2.0
                cy = ry + rh / 2.0
                self.kf.initialize((cx, cy, rw, rh), frame_ts, R_cam_at_frame)
                self.get_logger().info("Kalman Filter re-initialized due to tracker catchup.")
            # 否则，仅在本帧产生了有效新测量时，才用 update 校正滤波器
            elif measurement_updated:
                # 使用原始 float 追踪结果，避免整数量化噪声
                rx, ry, rw, rh = self._raw_tracker_box
                cx = rx + rw / 2.0
                cy = ry + rh / 2.0
                self.kf.update((cx, cy, rw, rh), frame_ts, R_cam_at_frame)
            
            # 用 predict_only 查询实时位置（不修改滤波器状态和历史）
            current_time = self.get_clock().now().nanoseconds / 1e9
            realtime_box_c = self.kf.predict_only(current_time, current_R_cam)
            
            # 在图像上画出实时预测框（红色）
            if realtime_box_c is not None:
                rt_cx, rt_cy, rt_w, rt_h = realtime_box_c
                rt_x = rt_cx - rt_w / 2.0
                rt_y = rt_cy - rt_h / 2.0
                realtime_box = (int(rt_x), int(rt_y), int(rt_w), int(rt_h))
                
                # 绘制实时的红色预测框
                x1, y1 = int(rt_x), int(rt_y)
                x2, y2 = int(rt_x + rt_w), int(rt_y + rt_h)
                cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(processed_frame, "Real-Time Pred", (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        
        self.publish_detections(realtime_box, current_stamp)

        if self.last_status_text_index != status_text_index and status_text_index >= 0:
            status_msg = StatusText()
            status_msg.severity = StatusText.INFO
            status_msg.text = f"Tracker: {TrackerState[status_text_index]}"
            self.tracker_state_publisher.publish(Int8(data=status_text_index))
            self.status_text_publisher.publish(status_msg)
            self.last_status_text_index = status_text_index

        cv2.putText(processed_frame, display_info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # --- 关闭 body 计时窗，记录 body/rpc/delta（仅 profile） ---
        if self.PROFILE:
            if _t_body0 is not None:
                self._prof['body'].append((time.perf_counter() - _t_body0) * 1000.0)
            if self._last_rpc_seconds is not None:
                self._prof['rpc'].append(self._last_rpc_seconds * 1000.0)
            self._prof['delta'].append((time.time() - frame_ts) * 1000.0)  # legacy wall-simclock

        # 发布图像消息，确保时间戳一致（受 show_video 控制；默认开，无下游订阅者）
        # 订阅者门控: 无人观看时跳过 4.4MB cv2_to_imgmsg + DDS 编组(~5-15ms/帧)。
        # 注: `ros2 topic hz` 本身就是订阅者, 测量时会自动恢复发布(即所见即观看成本)。
        if self.SHOW_VIDEO and self.image_publisher.get_subscription_count() > 0:
            _t_pub0 = time.perf_counter() if self.PROFILE else None
            img_msg = self.bridge.cv2_to_imgmsg(processed_frame, "bgr8")
            img_msg.header.stamp = current_stamp
            img_msg.header.frame_id = "camera_frame"
            self.image_publisher.publish(img_msg)
            if self.PROFILE and _t_pub0 is not None:
                self._prof['pub'].append((time.perf_counter() - _t_pub0) * 1000.0)

        # --- 每 60 帧打印一次分阶段统计（替代逐帧 delta time 打印） ---
        if self.PROFILE:
            self._prof_n += 1
            if self._prof_n % 60 == 0:
                self._emit_prof()

        return True

    def _emit_prof(self):
        """每 60 帧打印一次分阶段计时统计（mean/p95/max，毫秒），用于定位周期性卡顿来源。
        读取指引：dt=帧间间隔；rpc/body/pub=帧内各阶段；delta=legacy wall-simclock（含 -0.05s 偏置）。
        worst 按 max 归因；gc=(gen0,gen1,gen2)，gen2 周期性冲高后回落即 GC 停顿信号。"""
        def _stat(d):
            if not d:
                return (0.0, 0.0, 0.0)
            s = sorted(d)
            mean = sum(s) / len(s)
            p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
            return (mean, p95, s[-1])  # max = 排序后最后一个

        def _fmt(m):
            return f"{m[0]:5.1f}/{m[1]:5.1f}/{m[2]:6.1f}"

        stages = {k: _stat(v) for k, v in self._prof.items() if k != 'delta'}
        worst = max(stages, key=lambda k: stages[k][2])  # 按 max 归因
        d = _stat(self._prof['delta'])
        print(
            f"[prof {self._prof_n}f] "
            f"dt {_fmt(stages['dt'])} | rpc {_fmt(stages['rpc'])} | "
            f"body {_fmt(stages['body'])} | pub {_fmt(stages['pub'])} | "
            f"delta {_fmt(d)} | worst={worst} | gc={gc.get_count()}"
        )

    def publish_detections(self, box, timestamp=None):
        """发布检测到的边界框"""
        # detection_array = Detection2DArray()
        # detection_array.header.stamp = timestamp if timestamp else self.get_clock().now().to_msg()
        # detection_array.header.frame_id = "camera_frame" # 或者其他合适的frame id

        detection = Detection2D()
        detection.header.stamp = timestamp if timestamp else self.get_clock().now().to_msg()
        if (box is None):
            detection.header.frame_id = ""
        else:
            detection.header.frame_id = "camera_frame"  # 或者其他合适的frame id
            x, y, w, h = box
            
            # 填充 BoundingBox2D
            bbox = BoundingBox2D()
            bbox.center.position.x = float(x + w / 2)
            bbox.center.position.y = float(y + h / 2)
            bbox.size_x = float(w)
            bbox.size_y = float(h)
            detection.bbox = bbox

        # 填充类别和分数（这里是示例）
        # hypothesis = ObjectHypothesisWithPose()
        # hypothesis.hypothesis.class_id = str(self.TARGET_CLASS_ID)
        # hypothesis.hypothesis.score = 1.0  # 因为这是追踪结果，所以置信度设为1.0
        # detection.results.append(hypothesis)
        
        # detection_array.detections.append(detection)
        self.detection_publisher.publish(detection)

    def destroy_node(self):
        """节点销毁时的清理工作"""
        # self.get_logger().info("Shutting down...")
        print("Shutting down...")
        # self.timer.cancel()
        shared_data["exit_event"].set()
        if hasattr(self, 'work_thread') and self.work_thread.is_alive():
            self.work_thread.join()
        if hasattr(self, 'trt_thread') and self.trt_thread.is_alive():
            self.trt_thread.join()
        if self.gimbal_thread and self.gimbal_thread.is_alive():
             self.gimbal_thread.join()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AirSimTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()

if __name__ == '__main__':
    main()
    rclpy.shutdown()
