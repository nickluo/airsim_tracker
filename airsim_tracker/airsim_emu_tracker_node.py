# -*- coding: utf-8 -*-
from typing import Dict, Tuple
from xmlrpc import client
import cv2
import threading
import time
import numpy as np
import cosysairsim as airsim
import os
import sys
from collections import OrderedDict, deque

# ROS2 Imports
import rclpy
import rclpy.qos
from rclpy.node import Node
from std_msgs.msg import String, Bool
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from vision_msgs.msg import Detection2D
from cv_bridge import CvBridge

class KalmanFilter:
    """
    一个从零开始实现的卡尔曼滤波器，用于边界框追踪。
    此版本支持“回溯”校正，以处理延迟的检测结果。

    核心功能：
    - 维护一个状态历史记录。
    - `predict(timestamp)`: 预测到指定时间戳的状态，用于实时获取目标位置。
    - `correct(box, timestamp)`: 使用一个可能延迟的测量值，回溯校正历史状态并更新到当前。

    状态向量 (x): [cx, cy, w, h, vx, vy]
    测量向量 (z): [cx, cy, w, h]
    """

    def __init__(self, history_len=60):
        """
        :param history_len: 状态历史记录的最大长度。
        """
        self.dim_x = 6
        self.dim_z = 4
        self.x = np.zeros((self.dim_x, 1), dtype=np.float32)
        self.P = np.eye(self.dim_x, dtype=np.float32) * 1000.0
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0]
        ], dtype=np.float32)

        q = 1e-2
        self.Q = np.diag([q, q, q, q, q*10, q*10]).astype(np.float32)
        
        r = 1e-1
        self.R = (np.eye(self.dim_z) * r).astype(np.float32)
        
        self._initialized = False
        
        # 新增：状态历史记录，使用deque可以高效地在末尾添加和在开头删除
        self.history = deque(maxlen=history_len)

    def initialize(self, box, timestamp):
        """
        使用第一个检测框和时间戳初始化滤波器。
        """
        cx, cy, w, h = box
        self.x = np.array([[cx], [cy], [w], [h], [0.], [0.]], dtype=np.float32)
        self.P = np.eye(self.dim_x, dtype=np.float32)
        self.P[4:, 4:] *= 1000.  # 对速度不确定

        self._initialized = True
        
        # 清空并初始化历史记录
        self.history.clear()
        self.history.append((float(timestamp), self.x.copy(), self.P.copy()))

    def predict(self, timestamp):
        """
        预测到指定时间戳的状态，并将结果存入历史记录。
        在没有检测结果时，调用此函数以获得对目标当前位置的最佳估计。
        :param timestamp: 需要预测到的当前时间戳。
        :return: (x, y, w, h) 格式的预测边界框。
        """
        if not self._initialized or not self.history:
            return None

        # 从历史记录的最新状态开始预测
        last_ts, last_x, last_P = self.history[-1]

        dt = float(timestamp) - last_ts
        if dt < 0:
            # 时间戳必须是单调递增的
            return self._get_box_from_state(last_x)

        F = self._get_transition_matrix(dt)
        predicted_x = F @ last_x
        predicted_P = F @ last_P @ F.T + self.Q

        # 将新的预测状态存入历史
        self.history.append((float(timestamp), predicted_x, predicted_P))
        
        # 更新滤波器当前状态为最新预测值
        self.x, self.P = predicted_x, predicted_P
        
        return self._get_box_from_state(self.x)

    def update(self, box, timestamp):
        """
        使用一个（可能延迟的）测量值来校正状态历史。
        这会触发一次“回溯”更新，然后将校正传播至今。
        :param box: (cx, cy, w, h) 格式的测量边界框。
        :param timestamp: 测量发生时的时间戳。
        :return: (cx, cy, w, h) 格式的、经过回溯校正后的当前最新边界框。
        """
        if not self._initialized:
            self.initialize(box, timestamp)
            return self._get_box_from_state(self.x)

        measurement_ts = float(timestamp)

        # 1. 在历史记录中找到测量时间点的位置
        # 从后向前查找，因为延迟的测量通常比较接近现在
        base_idx = -1
        for i in range(len(self.history) - 1, -1, -1):
            if self.history[i][0] <= measurement_ts:
                base_idx = i
                break
        
        if base_idx == -1:
            # 测量值比所有历史记录都早，无法处理，重新初始化
            self.initialize(box, timestamp)
            return self._get_box_from_state(self.x)

        # 2. 从该时间点前的状态 (`base_state`) 开始进行校正
        base_ts, base_x, base_P = self.history[base_idx]
        
        # 3. 预测到测量发生的时间点
        dt = measurement_ts - base_ts
        F = self._get_transition_matrix(dt)
        predicted_x = F @ base_x
        predicted_P = F @ base_P @ F.T + self.Q

        # 4. 使用测量值进行校正
        z = self._box_to_measurement(box)
        y = z - self.H @ predicted_x  # 形状: (4,1)
        S = self.H @ predicted_P @ self.H.T + self.R  # 形状: (4,4)
        K = predicted_P @ self.H.T @ np.linalg.inv(S)  # 形状: (6,4)
        corrected_x = predicted_x + K @ y  # 形状: (6,1)
        I = np.eye(self.dim_x, dtype=np.float32)
        # 使用 Joseph 形式以保持数值稳定性
        KH = K @ self.H
        corrected_P = (I - KH) @ predicted_P @ (I - KH).T + K @ self.R @ K.T

        # corrected_P = (I - K @ self.H) @ predicted_P

        # 5. 回溯完成，现在需要重建历史记录
        # 保留基准点之前的所有历史
        new_history = deque(list(self.history)[:base_idx + 1], maxlen=self.history.maxlen)
        # 添加刚刚校正过的状态
        new_history.append((measurement_ts, corrected_x, corrected_P))

        # 6. 重新预测所有后续的状态（将校正的影响传播至今）
        for i in range(base_idx + 1, len(self.history)):
            prev_ts, prev_x, prev_P = new_history[-1]
            current_ts, _, _ = self.history[i]
            
            dt = current_ts - prev_ts
            F = self._get_transition_matrix(dt)
            
            repredicted_x = F @ prev_x
            repredicted_P = F @ prev_P @ F.T + self.Q
            new_history.append((current_ts, repredicted_x, repredicted_P))

        self.history = new_history
        # 更新滤波器的当前状态为历史记录中的最新状态
        _, self.x, self.P = self.history[-1]
        
        return self._get_box_from_state(self.x)

    def _get_transition_matrix(self, dt):
        """根据时间差 dt 创建状态转移矩阵 F"""
        return np.array([
            [1, 0, 0, 0, dt,  0], 
            [0, 1, 0, 0,  0, dt],
            [0, 0, 1, 0,  0,  0],
            [0, 0, 0, 1,  0,  0],
            [0, 0, 0, 0,  1,  0],
            [0, 0, 0, 0,  0,  1]
        ], dtype=np.float32)

    def _box_to_measurement(self, box):
        cx, cy, w, h = box
        return np.array([[cx], [cy], [w], [h]], dtype=np.float32)

    def _get_box_from_state(self, state_vec):
        """从状态向量中提取 (cx, cy, w, h) 格式的边界框"""
        cx, cy, w, h = state_vec[0, 0], state_vec[1, 0], state_vec[2, 0], state_vec[3, 0]
        return cx, cy, w, h

class CameraModel:
    """模拟相机,根据3D位置生成2D检测框信息,并检查FOV"""
    def __init__(self, focal_length, fov, target_size, pos_dev, size_dev):
        self.f = focal_length
        self.target_size = target_size
        self.max_angle_rad = fov / 2.0
        self.pos_dev = pos_dev
        self.size_dev = size_dev

    def project(self, drone_pos, psi, target_pos) -> Tuple[Dict[str, float], bool]:
        """将3D世界中的目标投影到相机平面。"""
        los_W = target_pos - drone_pos
        
        cpsi, spsi = np.cos(psi), np.sin(psi)
        R_W_C = np.array([[cpsi, spsi, 0], [-spsi, cpsi, 0], [0, 0, 1]])
        los_C = R_W_C @ los_W
        
        dist_cam_x = los_C[0]
        if dist_cam_x <= 0.1: 
            return {'u': 0, 'v': 0, 'size': 0, 'azimuth': 0, 'elevation': 0}, False

        # angle_to_center = np.arctan2(np.sqrt(los_C[1]**2 + los_C[2]**2), dist_cam_x)
        # if angle_to_center > self.max_angle_rad: 
        #     return {'u': 0, 'v': 0, 'size': 0, 'azimuth': 0, 'elevation': 0}, False

        elevation = np.arctan2(-los_C[1], dist_cam_x)
        azimuth = np.arctan2(-los_C[2], dist_cam_x)
        if np.abs(azimuth) > self.max_angle_rad or np.abs(elevation) > self.max_angle_rad:
            return {'u': 0, 'v': 0, 'size': 0, 'azimuth': 0, 'elevation': 0}, False

        pixel_size = self.f * self.target_size / dist_cam_x
        bbox = {
            'size_x': pixel_size,
            'size_y': pixel_size * 0.6,
            'u': -self.f * los_C[1] / dist_cam_x,
            'v': -self.f * los_C[2] / dist_cam_x,
            'azimuth': azimuth,
            'elevation': elevation
        }
        return self.get_noisy_measurement(bbox), True
        # return bbox, True
    
    # def invert_projection(self, drone_pos, psi, target_pos, bbox) -> bool:
    #     """从2D检测框反推3D位置（仅用于验证）"""
    #     print(f'drone_pos: {drone_pos}, psi: {psi}, target_pos: {target_pos}')

    #     los_W = target_pos - drone_pos
        
    #     cpsi, spsi = np.cos(psi), np.sin(psi)
    #     R_W_C = np.array([[cpsi, spsi, 0], [-spsi, cpsi, 0], [0, 0, 1]])
    #     los_C = R_W_C @ los_W
        
    #     dist_cam_x = los_C[0]
    #     if dist_cam_x <= 0.1: 
    #         return False

    #     elevation = np.arctan2(-los_C[1], dist_cam_x)
    #     azimuth = np.arctan2(-los_C[2], dist_cam_x)
    #     if np.abs(azimuth) > self.max_angle_rad or np.abs(elevation) > self.max_angle_rad:
    #         return False

    #     # 反推距离
    #     est_dist_cam_x = self.f * self.target_size / bbox['size_x']
    #     est_los_C_y = -bbox['u'] * est_dist_cam_x / self.f
    #     est_los_C_z = -bbox['v'] * est_dist_cam_x / self.f
    #     est_los_C = np.array([est_dist_cam_x, est_los_C_y, est_los_C_z])

    #     # 转回世界坐标系
    #     R_C_W = R_W_C.T
    #     est_los_W = R_C_W @ est_los_C
    #     est_target_pos = drone_pos + est_los_W

    #     error = np.linalg.norm(est_target_pos - target_pos)
    #     print(f"反推位置误差: {error:.2f} 米")
    #     return True
        

    def get_noisy_measurement(self, bbox):
        """为检测框添加高斯噪声"""
        noisy_bbox = bbox.copy()
        noisy_bbox['u'] += np.random.normal(0, self.pos_dev)
        noisy_bbox['v'] += np.random.normal(0, self.pos_dev)
        noisy_bbox['size_x'] += np.random.normal(0, self.size_dev)
        noisy_bbox['size_y'] += np.random.normal(0, self.size_dev)
        # 确保尺寸为正
        noisy_bbox['size_x'] = max(1.0, noisy_bbox['size_x'])
        noisy_bbox['size_y'] = max(1.0, noisy_bbox['size_y'])
        noisy_bbox['azimuth'] = np.arctan(-noisy_bbox['v'] / self.f)
        noisy_bbox['elevation'] = np.arctan(-noisy_bbox['u'] / self.f)
        return noisy_bbox

class AirSimTrackerNode(Node):
    def __init__(self):
        super().__init__('airsim_emu_tracker_node')

        self.declare_parameter('target.pos', [0.0, 8.0, 41.75])
        self.declare_parameter('target.vel', [0.0, 0.0, 0.0])
        self.declare_parameter('intercept_distance', 1.0)
        self.declare_parameter('camera.fov_deg', 30.0)
        self.declare_parameter('camera.width_px', 640)

        self.fov = self.get_parameter("camera.fov_deg").get_parameter_value().double_value * np.pi / 180.0
        self.cam_width_px = self.get_parameter("camera.width_px").get_parameter_value().integer_value

        self.cam_focal_length = self.cam_width_px * 0.5 / np.tan(self.fov * 0.5)

        self.target_pos = np.array(self.get_parameter('target.pos').get_parameter_value().double_array_value)
        self.target_vel = np.array(self.get_parameter('target.vel').get_parameter_value().double_array_value)
        self.intercept_distance = self.get_parameter('intercept_distance').get_parameter_value().double_value

        self.create_subscription(Odometry, '/fpv/odom', self.odometry_callback, rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))
        # self.mission_complete_pub = self.create_publisher(Bool, '/fpv/mission_complete', rclpy.qos.qos_profile_system_default)
        self.detection_pub = self.create_publisher(Detection2D, '/fpv/target_bbox', rclpy.qos.QoSProfile(depth=10, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))
        self.bridge = CvBridge()

        self.filter_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.exit_event = threading.Event()

        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.get_logger().info("Successfully connected to AirSim.")

        self.last_image_ts = -1.0
        self.work_thread = threading.Thread(target=self.process, daemon=True)
        self.work_thread.start()

        self.control_timer = self.create_timer(0.02, self.control_callback)

        self.camera = CameraModel(
            focal_length=self.cam_focal_length,
            fov=self.fov,
            target_size=0.8,  # 目标实际尺寸，单位米
            pos_dev=1.0,
            size_dev=1.0
        )
        self.filter = KalmanFilter()

        self.current_pos = np.array([0.0, 0.0, 0.0])
        self.current_psi = 0.0
        self.odometry_received = False
        self.is_visible = False
        self.image_received = False

    def destroy_node(self):
        """节点销毁时的清理工作"""
        # self.get_logger().info("Shutting down...")
        print("Shutting down...")
        self.control_timer.cancel()
        self.exit_event.set()
        self.work_thread.join()
        # cv2.destroyAllWindows()
        super().destroy_node()
    
    def control_callback(self):
        # Gimbal control to keep AirSim camera pointing forward
        interceptor_name = "Copter"
        # self.client.enableApiControl(True, interceptor_name)
        # pose = self.client.simGetObjectPose(interceptor_name)
        pose = self.client.simGetVehiclePose(interceptor_name)
        roll_rad, pitch_rad, yaw_rad = airsim.quaternion_to_euler_angles(pose.orientation)
        camera_orientation = airsim.euler_to_quaternion(0, 0, yaw_rad)  # 保持水平，只使用偏航角
        # camera_orientation = airsim.euler_to_quaternion(-roll_rad, -pitch_rad, 0)  # 保持水平，只使用偏航角
        # delta = airsim.Vector3r(-0.7, 0, -0.45)  # 相对于无人机位置的偏移
        delta = airsim.Vector3r(0.3, 0.0, -0.45)  # 相对于无人机位置的偏移
        self.client.simSetCameraPose("0", airsim.Pose(delta, camera_orientation), interceptor_name)

        if not self.odometry_received  or not self.image_received:
            return

        self.filter_lock.acquire()
        box = self.filter.predict(time.time())
        self.filter_lock.release()

        detection_msg = Detection2D()
        detection_msg.header.stamp = self.get_clock().now().to_msg()
        if not self.is_visible:
            self.get_logger().info("Target lost!")
            detection_msg.header.frame_id = ""
            self.detection_pub.publish(detection_msg)
        elif box is not None:
            cx, cy, w, h = box
            detection_msg.header.stamp = self.get_clock().now().to_msg()
            detection_msg.header.frame_id = "camera_frame"
            detection_msg.bbox.center.position.x = float(cx)
            detection_msg.bbox.center.position.y = float(cy)
            detection_msg.bbox.center.theta = 0.0
            detection_msg.bbox.size_x = float(w)
            detection_msg.bbox.size_y = float(h)
            self.detection_pub.publish(detection_msg)

    def odometry_callback(self, msg):
        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w
        cpsi = 1 - 2*(qy**2 + qz**2)  # cos(psi) 从四元数
        spsi = 2*(qw*qz + qx*qy)      # sin(psi) 从四元数
        
        self.state_lock.acquire()
        self.current_pos = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z])
        self.current_psi = np.arctan2(spsi, cpsi)
        self.odometry_received = True
        self.state_lock.release()

        # print(f'self.current_psi = {np.rad2deg(self.current_psi) }')

        # self.get_logger().info(f"Received odometry: Position({msg.pose.pose.position.x}, {msg.pose.pose.position.y}, {msg.pose.pose.position.z})")
        distance = np.linalg.norm(self.current_pos - self.target_pos)
        if distance < self.intercept_distance:
            self.get_logger().info(f"Drone intercepted with final distance {distance} m. Mission complete!")
            # self.mission_complete_pub.publish(Bool(data=True))


    def process(self):
        self.image_client = airsim.MultirotorClient()
        self.image_client.confirmConnection()
        # self.get_logger().info("Successfully connected to AirSim.")
        self.image_request = airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
        while not self.exit_event.is_set():
            self.process_frame_callback()
        cv2.destroyAllWindows()

    def read_image_from_airsim(self):
        """从AirSim读取一帧图像"""
        responses = self.image_client.simGetImages([self.image_request])
        response = responses[0]
        if response.image_data_uint8 and len(response.image_data_uint8) > 0: # type: ignore
            ts = response.time_stamp * 1e-9  # 转换为秒
            img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            img_bgr = img1d.reshape(response.height, response.width, 3)
            return img_bgr, ts
        return None, 0.0
    
    def process_frame_callback(self):
        """主回调函数，处理每一帧"""
        frame, ts = self.read_image_from_airsim()
        if frame is None:
            return
        t0 = time.perf_counter()
        processed_frame = frame.copy()

        if not self.odometry_received:
            cv2.imshow("AirSim Emulation Tracker", processed_frame)
            if cv2.waitKey(1) & 0xFF == 27: # 按ESC键退出
                pass
            return
        self.state_lock.acquire()
        current_pos = self.current_pos.copy()
        current_psi = self.current_psi
        self.state_lock.release()

        result, self.is_visible = self.camera.project(current_pos, current_psi, self.target_pos)

        # if self.is_visible:
        #     self.camera.invert_projection(current_pos, current_psi, self.target_pos, result)

        self.image_received = True
        if self.is_visible:
            cx = self.cam_width_px / 2 + result['u']
            cy = self.cam_width_px / 2 + result['v']
            w = result['size_x']
            h = result['size_y']
            x = cx - w / 2
            y = cy - h / 2
            cv2.rectangle(processed_frame, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
            cv2.circle(processed_frame, (int(cx), int(cy)), 3, (0, 0, 255), -1)
            # print(f"Detection at time {ts}: (cx, cy, w, h)=({cx:.1f}, {cy:.1f}, {w:.1f}, {h:.1f})")

            self.filter_lock.acquire()
            box = self.filter.update((cx, cy, w, h), ts)
            self.filter_lock.release()

            if box is not None:
                cx_f, cy_f, w_f, h_f = box
                x_f = cx_f - w_f / 2
                y_f = cy_f - h_f / 2
                cv2.rectangle(processed_frame, (int(x_f), int(y_f)), (int(x_f + w_f), int(y_f + h_f)), (255, 0, 0), 2)
                cv2.circle(processed_frame, (int(cx_f), int(cy_f)), 3, (255, 0, 0), -1)
        
        cv2.imshow("AirSim Emulation Tracker", processed_frame)
        if cv2.waitKey(1) & 0xFF == 27: # 按ESC键退出
            pass

def main(args=None):
    rclpy.init(args=args)
    node = AirSimTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()