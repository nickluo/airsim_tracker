# -*- coding: utf-8 -*-
from time import time
from typing import Dict, Tuple
from xmlrpc import client
import cv2
import threading
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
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
from geometry_msgs.msg import TwistStamped
from cv_bridge import CvBridge

from .kalman_filter import KalmanFilter
from .target_los import TargetLosEstimator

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

        azimuth = np.arctan2(los_C[1], dist_cam_x)
        elevation = np.arctan2(los_C[2], dist_cam_x)
        if np.abs(azimuth) > self.max_angle_rad or np.abs(elevation) > self.max_angle_rad:
            return {'u': 0, 'v': 0, 'size': 0, 'azimuth': 0, 'elevation': 0}, False

        pixel_size = self.f * self.target_size / dist_cam_x
        bbox = {
            'size_x': pixel_size,
            'size_y': pixel_size * 1.5,
            'u': -self.f * los_C[1] / dist_cam_x,
            'v': -self.f * los_C[2] / dist_cam_x,
            'azimuth': azimuth,
            'elevation': elevation
        }
        return self.get_noisy_measurement(bbox), True
        # return bbox, True
    
    def project_rot(self, drone_pos, R_W_C, target_pos) -> Tuple[Dict[str, float], bool]:
        """将3D世界中的目标投影到相机平面。"""
        los_W = target_pos - drone_pos
        los_C = R_W_C @ los_W
        
        dist_cam_x = los_C[0]
        if dist_cam_x <= 0.1: 
            return {'u': 0, 'v': 0, 'size': 0, 'azimuth': 0, 'elevation': 0}, False

        # angle_to_center = np.arctan2(np.sqrt(los_C[1]**2 + los_C[2]**2), dist_cam_x)
        # if angle_to_center > self.max_angle_rad: 
        #     return {'u': 0, 'v': 0, 'size': 0, 'azimuth': 0, 'elevation': 0}, False

        azimuth = np.arctan2(los_C[1], dist_cam_x)
        elevation = np.arctan2(los_C[2], dist_cam_x)
        if np.abs(azimuth) > self.max_angle_rad or np.abs(elevation) > self.max_angle_rad:
            return {'u': 0, 'v': 0, 'size': 0, 'azimuth': 0, 'elevation': 0}, False

        pixel_size = self.f * self.target_size / dist_cam_x
        bbox = {
            'size_x': pixel_size,
            'size_y': pixel_size * 1.5,
            'u': -self.f * los_C[1] / dist_cam_x,
            'v': -self.f * los_C[2] / dist_cam_x,
            'azimuth': azimuth,
            'elevation': elevation
        }
        return self.get_noisy_measurement(bbox), True
    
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
        noisy_bbox['azimuth'] = np.arctan(-noisy_bbox['u'] / self.f)
        noisy_bbox['elevation'] = np.arctan(-noisy_bbox['v'] / self.f)
        return noisy_bbox

class AirSimEmuTrackerNode(Node):
    def __init__(self):
        super().__init__('airsim_emu_tracker_node')

        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.get_logger().info("Successfully connected to AirSim.")

        # self.declare_parameter('target.pos', [0.0, 8.0, 41.75])
        # self.declare_parameter('target.vel', [0.0, 0.0, 0.0])
        self.declare_parameter('intercept_distance', 1.0)
        self.declare_parameter('camera.fov_deg', 72.0)
        self.declare_parameter('camera.width_px', 1536)
        self.declare_parameter('camera.height_px', 960)

        self.fov = self.get_parameter("camera.fov_deg").get_parameter_value().double_value * np.pi / 180.0
        self.cam_width_px = self.get_parameter("camera.width_px").get_parameter_value().integer_value
        self.cam_height_px = self.get_parameter("camera.height_px").get_parameter_value().integer_value

        self.cam_focal_length = self.cam_width_px * 0.5 / np.tan(self.fov * 0.5)
        self.los_estimator = TargetLosEstimator(
            self.cam_focal_length, (self.cam_width_px / 2, self.cam_height_px / 2))

        self.target_pos = np.array([0.0, 0.0, 0.0])
        # self.target_pos = np.array(self.get_parameter('target.pos').get_parameter_value().double_array_value)
        # self.target_vel = np.array(self.get_parameter('target.vel').get_parameter_value().double_array_value)
        self.intercept_distance = self.get_parameter('intercept_distance').get_parameter_value().double_value

        self.create_subscription(Odometry, '/fpv/odom', self.odometry_callback, rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))
        # self.mission_complete_pub = self.create_publisher(Bool, '/fpv/mission_complete', rclpy.qos.qos_profile_system_default)
        self.detection_pub = self.create_publisher(Detection2D, '/fpv/target_bbox', rclpy.qos.QoSProfile(depth=10, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))
        self.los_pub = self.create_publisher(TwistStamped, '/fpv/target_los', 10)
        self.bridge = CvBridge()

        self.filter_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.exit_event = threading.Event()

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
        self.filter = KalmanFilter(
            focal_length=self.cam_focal_length,
            img_center=(self.cam_width_px / 2, self.cam_height_px / 2),
            r_pos=1.0, r_size=1.0, q_a=10.0, q_size=1e-2
        )

        self.current_pos = np.array([0.0, 0.0, 0.0])
        self.current_psi = 0.0
        self.current_R = np.eye(3)
        self.odometry_received = False
        self.is_visible = False
        self.image_received = False
        self.state_history = deque(maxlen=100)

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
        # interceptor_name = "Copter"
        # # self.client.enableApiControl(True, interceptor_name)
        # # pose = self.client.simGetObjectPose(interceptor_name)
        # pose = self.client.simGetVehiclePose(interceptor_name)
        # roll_rad, pitch_rad, yaw_rad = airsim.quaternion_to_euler_angles(pose.orientation)
        # camera_orientation = airsim.euler_to_quaternion(0, 0, yaw_rad)  # 保持水平，只使用偏航角
        # # camera_orientation = airsim.euler_to_quaternion(-roll_rad, -pitch_rad, 0)  # 保持水平，只使用偏航角
        # # delta = airsim.Vector3r(-0.7, 0, -0.45)  # 相对于无人机位置的偏移
        # delta = airsim.Vector3r(0.3, 0.0, -0.45)  # 相对于无人机位置的偏移
        # self.client.simSetCameraPose("0", airsim.Pose(delta, camera_orientation), interceptor_name)

        if not self.odometry_received  or not self.image_received:
            return

        if not self.state_history:
            return
        current_R = self.state_history[-1][3]

        self.filter_lock.acquire()
        box = self.filter.predict(time.time(), current_R)
        self.filter_lock.release()

        detection_msg = Detection2D()
        detection_msg.header.stamp = self.get_clock().now().to_msg()
        if not self.is_visible:
            self.get_logger().info("Target lost!")
            detection_msg.header.frame_id = ""
            self.detection_pub.publish(detection_msg)
            self.los_estimator.reset()
            self.los_pub.publish(TwistStamped(header=detection_msg.header))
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
            los = TwistStamped()
            los.header.stamp = detection_msg.header.stamp
            ts = los.header.stamp.sec + los.header.stamp.nanosec * 1e-9
            try:
                angles, rates = self.los_estimator.update((cx, cy), ts, current_R)
            except ValueError as error:
                self.get_logger().warning(f'Invalid target LOS: {error}', throttle_duration_sec=2.0)
                self.los_estimator.reset()
            else:
                los.header.frame_id = 'camera_flu'
                los.twist.linear.y, los.twist.linear.z = map(float, angles)
                los.twist.angular.y, los.twist.angular.z = map(float, rates)
            self.los_pub.publish(los)
    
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
    
    def get_state(self, client):
        ts = time.time()
        pose = client.simGetObjectPose('TargetDrone')
        target_pos = np.array([pose.position.y_val, pose.position.x_val, -pose.position.z_val]) # NED to ENU
        
        info = client.simGetCameraInfo("0", "Copter")  # Ensure camera exists
        # quat for [x, y, z, w] order
        q_ned = np.array([info.pose.orientation.x_val, info.pose.orientation.y_val, info.pose.orientation.z_val, info.pose.orientation.w_val])
        r_enu = self.quat2rot_from_ned2enu(q_ned)
        
        current_pos = np.array([info.pose.position.y_val, info.pose.position.x_val, -info.pose.position.z_val])
        current_R = r_enu.as_matrix()
        return ts, target_pos, current_pos, current_R

    def odometry_callback(self, msg):
        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w
        cpsi = 1 - 2*(qy**2 + qz**2)  # cos(psi) 从四元数
        spsi = 2*(qw*qz + qx*qy)      # sin(psi) 从四元数


        state = self.get_state(self.client)
        self.state_history.append(state)
        
        # print(f'self.current_psi = {np.rad2deg(self.current_psi) }')

        # self.get_logger().info(f"Received odometry: Position({msg.pose.pose.position.x}, {msg.pose.pose.position.y}, {msg.pose.pose.position.z})")
        self.odometry_received = True

        
        distance = np.linalg.norm(state[2] - state[1])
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
            ts = response.time_stamp * 1e-9 - 0.05  # 转换为秒
            img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            if img1d.size == response.height * response.width:
                # 灰度单通道传输 (settings.json CaptureGrayscale), 复制回 3 通道
                img_bgr = cv2.cvtColor(img1d.reshape(response.height, response.width), cv2.COLOR_GRAY2BGR)
            else:
                img_bgr = img1d.reshape(response.height, response.width, 3)
            
            # Extract synchronized camera pose at capture time
            # cam_pos = np.array([response.camera_position.y_val, response.camera_position.x_val, -response.camera_position.z_val]) # NED to ENU
            # q_ned = np.array([response.camera_orientation.x_val, response.camera_orientation.y_val, response.camera_orientation.z_val, response.camera_orientation.w_val])
            # r_enu = self.quat2rot_from_ned2enu(q_ned)
            # cam_R = r_enu.as_matrix()
            
            return img_bgr, ts
        return None, 0.0
    
    def process_frame_callback(self):
        """主回调函数，处理每一帧"""
        frame, ts = self.read_image_from_airsim()
        if frame is None:
            return
        # t0 = time.perf_counter()
        # t0 = time.time()
        # print(f'ts: {ts}, t0: {t0}')
        processed_frame = frame.copy()

        if not self.odometry_received:
            cv2.imshow("AirSim Emulation Tracker", processed_frame)
            if cv2.waitKey(1) & 0xFF == 27: # 按ESC键退出
                pass
            return

        # Get target drone pose immediately corresponding to this frame processing
        # pose = self.image_client.simGetObjectPose('TargetDrone')
        # target_pos = np.array([pose.position.y_val, pose.position.x_val, -pose.position.z_val]) # NED to ENU

        # find the closet ts in self.state_history
        idx = np.argmin([abs(ts - s[0]) for s in self.state_history])
        target_pos = self.state_history[idx][1]
        current_pos = self.state_history[idx][2]
        current_R = self.state_history[idx][3]
        
        # Update class members so other callbacks can access current synchronized states
        # self.current_pos = cam_pos
        # self.current_R = cam_R
        self.target_pos = target_pos

        result, self.is_visible = self.camera.project_rot(current_pos, current_R.T, target_pos)

        # if self.is_visible:
        #     self.camera.invert_projection(current_pos, current_psi, self.target_pos, result)

        self.image_received = True
        if self.is_visible:
            img_h, img_w = frame.shape[:2]
            cx = img_w / 2 + result['u']
            cy = img_h / 2 + result['v']
            w = result['size_x']
            h = result['size_y']
            x = cx - w / 2
            y = cy - h / 2
            cv2.rectangle(processed_frame, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
            cv2.circle(processed_frame, (int(cx), int(cy)), 3, (0, 0, 255), -1)
            # print(f"Detection at time {ts}: (cx, cy, w, h)=({cx:.1f}, {cy:.1f}, {w:.1f}, {h:.1f})")

            self.filter_lock.acquire()
            box = self.filter.update((cx, cy, w, h), ts, current_R)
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
    node = AirSimEmuTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()