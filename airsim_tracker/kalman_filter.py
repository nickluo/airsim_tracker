import numpy as np
from collections import deque

class KalmanFilter:
    """
    一个从零开始实现的卡尔曼滤波器，用于边界框追踪。
    此版本支持"回溯"校正，以处理延迟的检测结果。

    核心功能：
    - 维护一个状态历史记录。
    - `predict(timestamp)`: 预测到指定时间戳的状态，用于实时获取目标位置。
    - `update(box, timestamp)`: 使用一个可能延迟的测量值，回溯校正历史状态并更新到当前。

    状态向量 (x): [cx, cy, w, h, vx, vy]
    测量向量 (z): [cx, cy, w, h]
    """

    def __init__(self, focal_length, img_center, history_len=60,
                 r_pos=4.0, r_size=4.0, q_a=5e4, q_size=1e3):
        """
        :param focal_length: 相机焦距（像素）。
        :param img_center: 图像中心坐标 (cx0, cy0)。
        :param history_len: 状态历史记录的最大长度。
        :param r_pos: 位置测量噪声方差（像素²）。默认 25.0 对应 ~5px 标准差。
        :param r_size: 尺寸测量噪声方差（像素²）。默认 9.0 对应 ~3px 标准差。
        :param q_a: 加速度过程噪声谱密度。越大越灵敏，但也越容易振荡。
        :param q_size: 尺寸过程噪声。
        """
        self.f = focal_length
        self.cx0 = img_center[0]
        self.cy0 = img_center[1]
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

        # 测量噪声协方差 R：位置和尺寸分开设置
        self.R = np.diag([r_pos, r_pos, r_size, r_size]).astype(np.float32)
        
        # 保存过程噪声参数
        self._q_a = q_a
        self._q_size = q_size
        
        self._initialized = False
        
        # 状态历史记录，使用deque可以高效地在末尾添加和在开头删除
        self.history = deque(maxlen=history_len)

    def _get_process_noise(self, dt):
        """
        根据时间差 dt 动态计算过程噪声协方差 Q。
        使用连续白噪声加速度 (CWNA) 模型：假设目标的加速度为白噪声，
        由此推导出位置和速度之间的耦合过程噪声。
        """
        dt = max(1e-6, float(dt))
        
        q_a = self._q_a
        q_size = self._q_size
        
        dt2 = dt * dt
        dt3 = dt2 * dt
        
        Q = np.zeros((6, 6), dtype=np.float32)
        # cx-vx 耦合子块
        Q[0, 0] = q_a * dt3 / 3.0
        Q[0, 4] = q_a * dt2 / 2.0
        Q[4, 0] = q_a * dt2 / 2.0
        Q[4, 4] = q_a * dt
        # cy-vy 耦合子块
        Q[1, 1] = q_a * dt3 / 3.0
        Q[1, 5] = q_a * dt2 / 2.0
        Q[5, 1] = q_a * dt2 / 2.0
        Q[5, 5] = q_a * dt
        # w, h 尺寸噪声
        Q[2, 2] = q_size * dt
        Q[3, 3] = q_size * dt
        
        return Q

    def _pixel_to_ray(self, cx, cy):
        """将绝对像素坐标转换为相机坐标系下的单位方向向量"""
        u = cx - self.cx0
        v = cy - self.cy0
        return np.array([1.0, -u / self.f, -v / self.f])

    def _ray_to_pixel(self, ray):
        """将相机坐标系下的方向向量投影回绝对像素坐标"""
        u = -self.f * ray[1] / ray[0]
        v = -self.f * ray[2] / ray[0]
        return self.cx0 + u, self.cy0 + v

    def _rotate_predict(self, state_x, R_rel, dt):
        """
        使用相对旋转矩阵和时间差进行旋转补偿预测。
        """
        cx, cy, w, h, vx, vy = state_x.flatten()
        p_old = self._pixel_to_ray(cx, cy)
        v_old = np.array([0.0, -vx / self.f, -vy / self.f])
        p_new = R_rel @ (p_old + v_old * dt)
        cx_pred, cy_pred = self._ray_to_pixel(p_new)
        v_new = R_rel @ v_old
        vx_pred = -self.f * v_new[1]
        vy_pred = -self.f * v_new[2]
        return np.array([[cx_pred], [cy_pred], [w], [h], [vx_pred], [vy_pred]], dtype=np.float32)

    def initialize(self, box, timestamp, R_cam):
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
        self.history.append((float(timestamp), self.x.copy(), self.P.copy(), R_cam.copy()))

    def predict(self, timestamp, R_cam):
        """
        预测到指定时间戳的状态，并将结果存入历史记录。
        """
        if not self._initialized or not self.history:
            return None

        last_ts, last_x, last_P, last_R = self.history[-1]

        dt = float(timestamp) - last_ts
        if dt < 0:
            dt = 0.0

        R_rel = R_cam.T @ last_R
        predicted_x = self._rotate_predict(last_x, R_rel, dt)
        F = self._get_transition_matrix(dt)
        predicted_P = F @ last_P @ F.T + self._get_process_noise(dt)

        self.history.append((float(timestamp), predicted_x, predicted_P, R_cam.copy()))
        self.x, self.P = predicted_x, predicted_P
        
        return self._get_box_from_state(self.x)

    def predict_only(self, timestamp, R_cam):
        """
        只读预测：预测到指定时间戳的状态，但不修改内部状态和历史记录。
        用于查询"目标现在在哪"而不产生副作用。
        :param timestamp: 需要预测到的时间戳。
        :param R_cam: 该时刻相机的旋转矩阵。
        :return: (cx, cy, w, h) 格式的预测边界框，或 None。
        """
        if not self._initialized or not self.history:
            return None

        last_ts, last_x, last_P, last_R = self.history[-1]

        dt = float(timestamp) - last_ts
        if dt < 0:
            dt = 0.0

        R_rel = R_cam.T @ last_R
        predicted_x = self._rotate_predict(last_x, R_rel, dt)

        return self._get_box_from_state(predicted_x)

    def update(self, box, timestamp, R_cam):
        """
        使用一个测量值来校正状态历史，触发"回溯"更新。
        """
        if not self._initialized:
            self.initialize(box, timestamp, R_cam)
            return self._get_box_from_state(self.x)

        measurement_ts = float(timestamp)

        base_idx = -1
        for i in range(len(self.history) - 1, -1, -1):
            if self.history[i][0] <= measurement_ts:
                base_idx = i
                break
        
        if base_idx == -1:
            self.initialize(box, timestamp, R_cam)
            return self._get_box_from_state(self.x)

        base_ts, base_x, base_P, base_R = self.history[base_idx]
        
        dt = measurement_ts - base_ts
        F = self._get_transition_matrix(dt)
        R_rel = R_cam.T @ base_R
        predicted_x = self._rotate_predict(base_x, R_rel, dt)
        predicted_P = F @ base_P @ F.T + self._get_process_noise(dt)

        z = self._box_to_measurement(box)
        y = z - self.H @ predicted_x
        S = self.H @ predicted_P @ self.H.T + self.R
        K = predicted_P @ self.H.T @ np.linalg.inv(S)
        corrected_x = predicted_x + K @ y
        I = np.eye(self.dim_x, dtype=np.float32)
        KH = K @ self.H
        corrected_P = (I - KH) @ predicted_P @ (I - KH).T + K @ self.R @ K.T

        new_history = deque(list(self.history)[:base_idx + 1], maxlen=self.history.maxlen)
        new_history.append((measurement_ts, corrected_x, corrected_P, R_cam.copy()))

        for i in range(base_idx + 1, len(self.history)):
            prev_ts, prev_x, prev_P, prev_R = new_history[-1]
            current_ts, _, _, current_R = self.history[i]
            
            dt = current_ts - prev_ts
            F = self._get_transition_matrix(dt)
            R_rel = current_R.T @ prev_R
            repredicted_x = self._rotate_predict(prev_x, R_rel, dt)
            repredicted_P = F @ prev_P @ F.T + self._get_process_noise(dt)
            new_history.append((current_ts, repredicted_x, repredicted_P, current_R.copy()))

        self.history = new_history
        _, self.x, self.P, _ = self.history[-1]
        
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
