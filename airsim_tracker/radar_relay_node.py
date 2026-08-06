# -*- coding: utf-8 -*-
"""Simulated ground/relay radar for the AirSim interception stack.

模拟雷达的检测跟踪能力: 以固定频率 (默认 10 Hz) 同时输出目标与拦截器的三维坐标和速度,
带测量时间戳, 并注入雷达典型的量测误差 (1-5 m) 和数据链延时 (50-100 ms)。

The node reads AirSim ground truth for both vehicles, corrupts it with Gaussian noise, then
*holds* each sample in a release queue for the sampled latency before publishing it. The message
``header.stamp`` is the MEASUREMENT epoch (not the publish time), so a consumer can recover the
lag and extrapolate — this is what ``interceptor_node_relative_imm_ukf`` does.

Published (both ``nav_msgs/Odometry``, world ENU, twist in the SAME world frame):
  /fpv/radar/target        — target track
  /fpv/radar/interceptor   — interceptor track
  /fpv/radar_state         — ``std_msgs/Int8`` track status, same encoding as ``/fpv/tracker_state``
                             (0 = searching, 2 = tracking, 3 = lost). apm_bridge uses this to allow
                             the MISSION trigger on a radar lock alone, before vision acquires.

Subscribed:
  /fpv/tracker_trigger     — ``std_msgs/Header``, frame_id ON/OFF starts and stops the radar in
                             lockstep with the vision tracker (MISSION is ignored — the radar must
                             keep reporting through the engagement). Set ``radar.require_trigger``
                             false to make the radar free-running instead.

Frames: AirSim is NED, the rest of this workspace is ENU. Position and velocity both convert as
``[x, y, z]_ned -> [y, x, -z]_enu`` (same convention as ``airsim_emu_tracker_node.get_state``).
"""

import threading
from collections import deque

import numpy as np

import cosysairsim as airsim

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Header, Int8

# Mirrors the airsim_tracker /fpv/tracker_state encoding so both feeds are interchangeable
# to a consumer that only wants to know "is there a usable track right now".
RADAR_SEARCHING = 0
RADAR_TRACKING = 2
RADAR_LOST = 3


def ned_to_enu(v):
    """AirSim NED vector -> ENU. Applies to both positions and velocities."""
    return np.array([v.y_val, v.x_val, -v.z_val], dtype=float)


class RadarRelayNode(Node):
    def __init__(self):
        super().__init__('radar_relay_node')

        self.declare_parameter('radar.rate', 10.0)
        self.declare_parameter('radar.target_vehicle', 'TargetDrone')
        self.declare_parameter('radar.interceptor_vehicle', 'Copter')
        self.declare_parameter('radar.topic_target', '/fpv/radar/target')
        self.declare_parameter('radar.topic_interceptor', '/fpv/radar/interceptor')
        self.declare_parameter('radar.topic_state', '/fpv/radar_state')
        self.declare_parameter('radar.frame_id', 'map')
        # Measurement error. pos_noise_std is the constant floor; range_noise_frac adds a
        # range-proportional term so a distant track degrades like a real radar. With the defaults
        # the total 1-sigma is ~2 m close in and ~3 m at 200 m — inside the specified 1-5 m band.
        self.declare_parameter('radar.pos_noise_std', 2.0)
        self.declare_parameter('radar.range_noise_frac', 0.005)
        self.declare_parameter('radar.pos_noise_max', 5.0)
        self.declare_parameter('radar.vel_noise_std', 0.5)
        # Data-link + processing latency, resampled per report.
        self.declare_parameter('radar.delay_min', 0.05)
        self.declare_parameter('radar.delay_max', 0.10)
        # Coverage / reliability.
        self.declare_parameter('radar.max_range', 2000.0)
        self.declare_parameter('radar.dropout_prob', 0.0)
        # A track counts as usable only after this many consecutive good samples, and is declared
        # lost this long after the last one. Keeps the MISSION trigger off a single lucky frame.
        self.declare_parameter('radar.lock_samples', 5)
        self.declare_parameter('radar.lost_timeout', 1.0)
        # Start/stop with the vision tracker instead of free-running.
        self.declare_parameter('radar.require_trigger', True)
        self.declare_parameter('radar.topic_trigger', '/fpv/tracker_trigger')

        self.rate = float(self.get_parameter('radar.rate').value)
        self.target_vehicle = str(self.get_parameter('radar.target_vehicle').value)
        self.interceptor_vehicle = str(self.get_parameter('radar.interceptor_vehicle').value)
        self.frame_id = str(self.get_parameter('radar.frame_id').value)
        self.pos_noise_std = float(self.get_parameter('radar.pos_noise_std').value)
        self.range_noise_frac = float(self.get_parameter('radar.range_noise_frac').value)
        self.pos_noise_max = float(self.get_parameter('radar.pos_noise_max').value)
        self.vel_noise_std = float(self.get_parameter('radar.vel_noise_std').value)
        self.delay_min = float(self.get_parameter('radar.delay_min').value)
        self.delay_max = max(float(self.get_parameter('radar.delay_max').value), self.delay_min)
        self.max_range = float(self.get_parameter('radar.max_range').value)
        self.dropout_prob = float(self.get_parameter('radar.dropout_prob').value)
        self.lock_samples = max(1, int(self.get_parameter('radar.lock_samples').value))
        self.lost_timeout = float(self.get_parameter('radar.lost_timeout').value)
        self.require_trigger = bool(self.get_parameter('radar.require_trigger').value)

        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.get_logger().info('Radar relay connected to AirSim.')

        self.target_pub = self.create_publisher(
            Odometry, str(self.get_parameter('radar.topic_target').value), 10)
        self.interceptor_pub = self.create_publisher(
            Odometry, str(self.get_parameter('radar.topic_interceptor').value), 10)
        self.state_pub = self.create_publisher(
            Int8, str(self.get_parameter('radar.topic_state').value), 10)
        self.trigger_sub = self.create_subscription(
            Header, str(self.get_parameter('radar.topic_trigger').value), self.trigger_callback, 10)

        # (release_time_sec, target_msg, interceptor_msg)
        self.pending = deque(maxlen=64)
        self.pending_lock = threading.Lock()

        self.active = not self.require_trigger
        self.good_samples = 0
        self.last_good_time = -1.0
        self.had_lock = False
        self.state = RADAR_SEARCHING

        self.sample_timer = self.create_timer(1.0 / max(self.rate, 0.1), self.sample_callback)
        # Dispatch faster than the sample rate so the released latency is quantized finely.
        self.dispatch_timer = self.create_timer(0.005, self.dispatch_callback)
        self.state_timer = self.create_timer(0.2, self.publish_state)

        self.get_logger().info(
            f'Radar relay: {self.rate:.0f} Hz, pos_noise={self.pos_noise_std:.1f}m '
            f'(+{self.range_noise_frac * 100:.1f}%/range, cap {self.pos_noise_max:.1f}m), '
            f'vel_noise={self.vel_noise_std:.1f}m/s, delay={self.delay_min * 1e3:.0f}-'
            f'{self.delay_max * 1e3:.0f}ms, vehicles={self.interceptor_vehicle}/{self.target_vehicle}')
        self.get_logger().info(
            'Radar STANDBY — waiting for tracker_trigger ON'
            if self.require_trigger else 'Radar free-running (require_trigger=false)')

    # ------------------------------------------------------------------ trigger
    def trigger_callback(self, msg):
        if not self.require_trigger:
            return
        if msg.frame_id == 'ON' and not self.active:
            self.reset_track()
            self.active = True
            self.get_logger().info('Radar ON')
        elif msg.frame_id == 'OFF' and self.active:
            self.active = False
            self.reset_track()
            self.get_logger().info('Radar OFF')

    def reset_track(self):
        """Drop everything in flight so a restart cannot hand a consumer a pre-trigger sample or a
        stale TRACKING state (which would let the next trigger pulse jump straight to MISSION)."""
        with self.pending_lock:
            self.pending.clear()
        self.good_samples = 0
        self.last_good_time = -1.0
        self.had_lock = False
        self.state = RADAR_SEARCHING

    # ------------------------------------------------------------------ ground truth
    def read_truth(self, vehicle_name):
        """Return (pos_enu, vel_enu) for a vehicle, or None if AirSim refuses the query."""
        try:
            kin = self.client.simGetGroundTruthKinematics(vehicle_name=vehicle_name)
            return ned_to_enu(kin.position), ned_to_enu(kin.linear_velocity)
        except Exception as exc:  # noqa: BLE001 — AirSim raises bare RPC errors
            self.get_logger().warn(
                f'Ground-truth query failed for "{vehicle_name}": {exc}', throttle_duration_sec=5.0)
            return None

    # ------------------------------------------------------------------ sampling
    def sample_callback(self):
        if not self.active:
            return
        target = self.read_truth(self.target_vehicle)
        own = self.read_truth(self.interceptor_vehicle)
        if target is None or own is None:
            self.mark_bad()
            return

        target_pos, target_vel = target
        own_pos, own_vel = own
        rng = float(np.linalg.norm(target_pos - own_pos))
        if rng > self.max_range:
            self.mark_bad()
            return
        if self.dropout_prob > 0.0 and np.random.random() < self.dropout_prob:
            self.mark_bad()
            return

        # Position error grows with the slant range, as for a real radar (angular resolution x range).
        pos_std = min(self.pos_noise_std + self.range_noise_frac * rng, self.pos_noise_max)
        stamp = self.get_clock().now()
        target_msg = self.build_msg(stamp, target_pos, target_vel, pos_std)
        own_msg = self.build_msg(stamp, own_pos, own_vel, pos_std)

        delay = float(np.random.uniform(self.delay_min, self.delay_max))
        release = stamp.nanoseconds * 1e-9 + delay
        with self.pending_lock:
            self.pending.append((release, target_msg, own_msg))

        self.good_samples += 1
        self.last_good_time = stamp.nanoseconds * 1e-9

    def mark_bad(self):
        self.good_samples = 0

    # ------------------------------------------------------------------ track status
    def publish_state(self):
        """Track status on the /fpv/tracker_state contract, so apm_bridge can arm the MISSION
        trigger from a radar lock alone (before the camera has ever seen the target)."""
        if not self.active:
            self.state_pub.publish(Int8(data=RADAR_SEARCHING))
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        fresh = self.last_good_time > 0.0 and (now - self.last_good_time) < self.lost_timeout
        if fresh and self.good_samples >= self.lock_samples:
            self.had_lock = True
            new_state = RADAR_TRACKING
        elif self.had_lock:
            # Degrading from a confirmed lock reports LOST immediately, not SEARCHING: a consumer
            # gating on "2" must see the drop on the same sample the track becomes unusable.
            new_state = RADAR_LOST
        else:
            new_state = RADAR_SEARCHING
        if new_state != self.state:
            self.state = new_state
            self.get_logger().info(
                f'Radar state -> {["SEARCHING", "", "TRACKING", "LOST"][new_state]}')
        self.state_pub.publish(Int8(data=int(self.state)))

    def build_msg(self, stamp, pos, vel, pos_std):
        msg = Odometry()
        header = Header()
        header.stamp = stamp.to_msg()          # MEASUREMENT epoch, not the publish time
        header.frame_id = self.frame_id
        msg.header = header
        # Twist is reported in the SAME world frame as the pose (not a body frame): a radar measures
        # ground velocity, so there is no vehicle-attitude dependency to resolve.
        msg.child_frame_id = self.frame_id

        noisy_pos = pos + np.random.normal(0.0, pos_std, 3)
        noisy_vel = vel + np.random.normal(0.0, self.vel_noise_std, 3)
        msg.pose.pose.position.x = float(noisy_pos[0])
        msg.pose.pose.position.y = float(noisy_pos[1])
        msg.pose.pose.position.z = float(noisy_pos[2])
        msg.pose.pose.orientation.w = 1.0
        msg.twist.twist.linear.x = float(noisy_vel[0])
        msg.twist.twist.linear.y = float(noisy_vel[1])
        msg.twist.twist.linear.z = float(noisy_vel[2])

        pos_var = pos_std * pos_std
        vel_var = self.vel_noise_std * self.vel_noise_std
        pose_cov = [0.0] * 36
        twist_cov = [0.0] * 36
        for i in range(3):
            pose_cov[i * 7] = pos_var
            twist_cov[i * 7] = vel_var
        msg.pose.covariance = pose_cov
        msg.twist.covariance = twist_cov
        return msg

    # ------------------------------------------------------------------ delayed dispatch
    def dispatch_callback(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        due = []
        with self.pending_lock:
            while self.pending and self.pending[0][0] <= now:
                due.append(self.pending.popleft())
        for _, target_msg, own_msg in due:
            self.target_pub.publish(target_msg)
            self.interceptor_pub.publish(own_msg)


def main(args=None):
    rclpy.init(args=args)
    node = RadarRelayNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
