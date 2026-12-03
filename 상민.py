#!/usr/bin/env python3
"""
center_align.py  -  twolink 마커 중앙 정렬 + 거리 유지 노드

사용 : 기존 center_align 파일을 이 파일로 교체 (노드명·토픽·파라미터·main() 동일)

구독 : /aruco/poses (Pose) 또는 /aruco/pose (PoseStamped)   마커 위치 (카메라 좌표)
       camera_info, aligned depth                         픽셀 오차, RealSense 거리
       /robot_state (XYpos)                               실제 관절각
발행 : /des_value (CMD)                                    목표 관절각

제어 : 관측 자코비안 + 거리행 가중 DLS
       → smoothstep 소프트 데드밴드 → 감속거리 속도 제한 → 가속도 / 선행오차 제한
"""

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from twolink_msgs.msg import CMD, XYpos

# ---------------------------------------------------------------- 기구학
L1 = 0.143                          # 아래축 → 윗축 [m]
L2 = 0.115                          # 윗축 → 카메라 렌즈 [m]
Q2_STRAIGHT = -0.03125476           # 일자로 폈을 때 qpos2 [rad]
AXIS_SIGN = np.array([-1.0, -1.0])  # 기구학(시계방향 +) ↔ 센서 부호

# ---------------------------------------------------------------- 고정 상수
TIMEOUT = 0.5                       # 마커 / 로봇 상태 타임아웃 [s]
DIST_HOLD, DIST_ENTER, DIST_EXIT = 0.005, 0.010, 0.015   # 거리 밴드 [m]

# ---------------------------------------------------------------- 실행 중 변경 가능한 파라미터
LIVE = {
    'enabled': True,
    'target_distance': 0.35,   # [m]
    'kp': 1.8,                 # 중앙 정렬 게인
    'distance_kp': 2.0,        # 거리 게인
    'damping': 0.08,           # DLS 감쇠
    'max_velocity': 0.70,      # [rad/s]
    'max_acceleration': 2.0,   # [rad/s²]
    'max_lead': 0.30,          # 목표각 - 실제각 최대 [rad]
    'decel': 1.5,              # 목표 접근 감속도 [rad/s²]
    'alpha_xy': 0.45,          # 마커 x, y EMA
    'alpha_z': 0.15,           # 마커 z EMA (ArUco 거리)
    'alpha_z_depth': 0.35,     # 마커 z EMA (RealSense 거리)
    'deadband_px': 3.0,        # 중앙 정지 [px]
    'center_exit_scale': 2.5,  # 재작동 = deadband × 2.5
    'center_soft_scale': 4.0,  # 100% 게인 = deadband × 4
    'use_depth_camera': True,
}


def check(p):
    """파라미터 유효성. 문제 있으면 사유 문자열, 없으면 None."""
    for k, v in p.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if not math.isfinite(v) or v <= 0.0:
            return f'{k} must be > 0'
        if k.startswith('alpha') and v > 1.0:
            return f'{k} must be <= 1'
    if not 1.0 < p['center_exit_scale'] < p['center_soft_scale']:
        return 'need 1 < center_exit_scale < center_soft_scale'
    return None


def observation_jacobian(q2_sensor, marker, shift):
    """센서 관절속도 → [마커 좌우 각속도, 거리 변화율]."""
    x, y, z = marker
    bend = AXIS_SIGN[1] * (q2_sensor - Q2_STRAIGHT)

    right = np.array([L1 * math.cos(bend) + L2, L2])
    forward = np.array([L1 * math.sin(bend), 0.0])

    dx = -right - z
    dz = -forward + x
    px = x + shift

    angle_row = (z * dx - px * dz) / (px * px + z * z)
    distance_row = -(x * right + z * forward) / math.hypot(x, y, z)
    return np.vstack((angle_row, distance_row)) * AXIS_SIGN


def smooth_ramp(value, zero_at, full_at):
    """|v| ≤ zero_at → 0, ≥ full_at → 1, 사이는 smoothstep."""
    v = abs(value)
    if v <= zero_at:
        return 0.0
    if v >= full_at:
        return 1.0
    t = (v - zero_at) / (full_at - zero_at)
    return t * t * (3.0 - 2.0 * t)


class CenterAlign(Node):

    def __init__(self):
        super().__init__('center_align')

        # ------------------------------------------------ 파라미터
        for name, default in LIVE.items():
            setattr(self, name, self.declare_parameter(name, default).value)
        self.period = self.declare_parameter('control_period', 0.02).value
        self.angle_mode = self.declare_parameter('command_angle_mode', 'continuous').value
        info_topic = self.declare_parameter(
            'camera_info_topic', '/camera/camera/color/camera_info').value
        depth_topic = self.declare_parameter(
            'depth_topic', '/camera/camera/aligned_depth_to_color/image_raw').value

        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('Invalid command_angle_mode')
        err = check({k: getattr(self, k) for k in LIVE})
        if err or self.period <= 0.0:
            raise ValueError(err or 'control_period must be > 0')

        # ------------------------------------------------ 상태
        self.camera = None        # (fx, cx, tx, center_x, fy, cy, w, h)
        self.depth = None         # (image, scale)
        self.depth_time = 0.0
        self.depth_used = False
        self.marker = None
        self.marker_time = None
        self.q = None
        self.last_raw = None
        self.state_time = None
        self.last_tick = time.monotonic()
        self.reset()

        # ------------------------------------------------ 통신
        mq = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Pose, '/aruco/poses', self.marker_cb, mq)
        self.create_subscription(PoseStamped, '/aruco/pose', lambda m: self.marker_cb(m.pose), mq)
        self.create_subscription(CameraInfo, info_topic, self.camera_cb, qos_profile_sensor_data)
        self.create_subscription(Image, depth_topic, self.depth_cb, qos_profile_sensor_data)
        self.create_subscription(XYpos, '/robot_state', self.robot_cb, qos_profile_sensor_data)
        self.pub = self.create_publisher(CMD, '/des_value', 10)

        self.create_timer(self.period, self.control)
        self.add_on_set_parameters_callback(self.on_param)

        self.get_logger().info(
            f'center_align | target={self.target_distance:.2f} m | '
            f'vmax={self.max_velocity:.2f} rad/s | depth={self.use_depth_camera} | '
            f'enabled={self.enabled}')

    def reset(self):
        self.target = None
        self.velocity = np.zeros(2)
        self.centered = False
        self.at_distance = False

    # ================================================== 파라미터 실시간 변경
    def on_param(self, params):
        new = {p.name: (float(p.value) if isinstance(p.value, int)
                        and not isinstance(p.value, bool) else p.value)
               for p in params if p.name in LIVE}
        err = check({**{k: getattr(self, k) for k in LIVE}, **new})
        if err:
            return SetParametersResult(successful=False, reason=err)
        for k, v in new.items():
            setattr(self, k, v)
            self.get_logger().info(f'파라미터 변경: {k} = {v}')
        return SetParametersResult(successful=True)

    # ================================================== 콜백
    def camera_cb(self, msg):
        fx, cx, tx, fy, cy = msg.p[0], msg.p[2], msg.p[3], msg.p[5], msg.p[6]
        if msg.width <= 0 or fx <= 0 or fy <= 0 or not all(
                math.isfinite(v) for v in (fx, cx, tx, fy, cy)):
            self.camera = None
            return
        self.camera = (fx, cx, tx, (msg.width - 1) / 2.0, fy, cy, msg.width, msg.height)

    def depth_cb(self, msg):
        """정렬 깊이 영상 (cv_bridge 없이 numpy 변환)."""
        kind = {'16UC1': ('u2', 0.001), '32FC1': ('f4', 1.0)}.get(msg.encoding)
        if kind is None:
            return
        dtype = ('>' if msg.is_bigendian else '<') + kind[0]
        try:
            img = np.frombuffer(msg.data, dtype=dtype)
            img = img.reshape(msg.height, msg.step // img.itemsize)[:, :msg.width]
        except ValueError:
            return
        self.depth = (img, kind[1])
        self.depth_time = time.monotonic()

    def robot_cb(self, msg):
        raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if not np.isfinite(raw).all():
            return
        now = time.monotonic()
        if self.last_raw is None:
            self.q = raw.copy()
            self.get_logger().info(
                f'시작 각도 | 아래축={math.degrees(raw[0]):.2f}도 | '
                f'윗축={math.degrees(raw[1]):.2f}도')
        else:
            self.q += (raw - self.last_raw + math.pi) % math.tau - math.pi   # 1바퀴 경계 연속화
        if self.state_time is None or now - self.state_time >= TIMEOUT:
            self.reset()
        self.last_raw = raw
        self.state_time = now

    def marker_cb(self, msg):
        raw = (msg.position.x, msg.position.y, msg.position.z)
        if not all(math.isfinite(v) for v in raw) or raw[2] <= 0.0:
            return
        now = time.monotonic()

        # 방향은 ArUco, 거리는 RealSense 깊이로 보정
        rs_z = self.realsense_depth(raw, now)
        self.depth_used = rs_z is not None
        if self.depth_used:
            s = rs_z / raw[2]
            raw = (raw[0] * s, raw[1] * s, rs_z)

        if self.marker is None or now - self.marker_time >= TIMEOUT:
            self.marker = raw
        else:
            a, az = self.alpha_xy, (self.alpha_z_depth if self.depth_used else self.alpha_z)
            ox, oy, oz = self.marker
            self.marker = (a * raw[0] + (1 - a) * ox,
                           a * raw[1] + (1 - a) * oy,
                           az * raw[2] + (1 - az) * oz)
        self.marker_time = now

    def realsense_depth(self, raw, now):
        """마커 중심 7x7 깊이 중앙값 [m], 사용 불가면 None."""
        if (not self.use_depth_camera or self.depth is None or self.camera is None
                or now - self.depth_time > TIMEOUT):
            return None
        x, y, z = raw
        fx, cx, tx, _, fy, cy, w, h = self.camera
        img, scale = self.depth
        if img.shape != (h, w):
            return None
        u = int(round(cx + (fx * x + tx) / z))
        v = int(round(cy + fy * y / z))
        if not (0 <= u < w and 0 <= v < h):
            return None
        roi = img[max(0, v - 3):v + 4, max(0, u - 3):u + 4].astype(np.float64) * scale
        valid = roi[np.isfinite(roi) & (roi > 0.10) & (roi < 3.0)]
        return float(np.median(valid)) if valid.size >= 5 else None

    # ================================================== 오차
    def center_error(self):
        """반환: (각도 오차 rad | None, 소프트 게인, 중앙 여부, 로그 문자열)."""
        x, _, z = self.marker
        if self.camera is None:
            angle = error = math.atan2(x, z)
            enter = math.radians(0.4)
            text = f'{math.degrees(angle):+.2f} deg'
        else:
            fx, cx, tx, center_x = self.camera[:4]
            image_x = cx + (fx * x + tx) / z
            error = image_x - center_x
            if not math.isfinite(error):
                return None, 0.0, False, 'invalid'
            angle = math.atan2(image_x - cx, fx) - math.atan2(center_x - cx, fx)
            enter = self.deadband_px
            text = f'{error:+.1f} px'

        # 정지 중이면 재작동 경계부터, 이동 중이면 정지 경계까지 게인 0 (히스테리시스)
        zero_at = enter * (self.center_exit_scale if self.centered else 1.0)
        gain = smooth_ramp(error, zero_at, enter * self.center_soft_scale)
        return angle, gain, abs(error) <= zero_at, text

    def distance_terms(self, e):
        """반환: (유효 오차, 거리행 가중치, 거리 도달 여부)."""
        at_distance = abs(e) <= (DIST_EXIT if self.at_distance else DIST_ENTER)
        effective = math.copysign(max(0.0, abs(e) - DIST_HOLD), e)   # 밴드 안쪽 0.5cm 목표
        weight = smooth_ramp(e, DIST_HOLD, DIST_ENTER)                 # 0.5→1.0cm 에서 0→1
        return effective, weight, at_distance

    # ================================================== 운동 생성
    def move(self, desired, accel, dt):
        """속도 → 목표각 적분 (비율 유지 속도·가속도 제한, 선행 오차 제한)."""
        if self.target is None:
            self.target = self.q.copy()

        desired = desired / max(1.0, np.max(np.abs(desired)) / self.max_velocity)
        change = desired - self.velocity
        self.velocity += change / max(1.0, np.max(np.abs(change)) / max(accel * dt, 1e-9))
        if not np.any(desired) and np.max(np.abs(self.velocity)) < 1e-4:
            self.velocity.fill(0.0)

        lead = self.target + self.velocity * dt - self.q
        self.target = self.q + np.clip(lead, -self.max_lead, self.max_lead)

    def brake(self, dt):
        """decel 감속도로 부드럽게 정지 (목표각을 실제각으로 되돌리지 않음)."""
        if self.target is None:
            self.target = self.q.copy()
        if np.any(self.velocity):
            self.move(np.zeros(2), self.decel, dt)

    def track(self, angle, angle_gain, dist_eff, dist_w, dt):
        shift = self.camera[2] / self.camera[0] if self.camera else 0.0
        J = observation_jacobian(self.q[1], self.marker, shift)

        # 거리행 가중 DLS: 거리가 맞을수록 각도만 푸는 식으로 연속 전환
        W = np.diag([1.0, dist_w])
        Jw = W @ J
        A = Jw @ Jw.T + self.damping ** 2 * np.eye(2)
        solve = lambda r: Jw.T @ np.linalg.solve(A, W @ r)    # noqa: E731

        desired = solve(np.array([-self.kp * angle * angle_gain,
                                  -self.distance_kp * dist_eff]))

        # 감속거리 제한: |v| ≤ √(2·decel·|남은 Δq|) → 목표 직전 일정 감속도로 정지
        dq_left = float(np.linalg.norm(solve(np.array([-angle * angle_gain, -dist_eff]))))
        v_norm = float(np.linalg.norm(desired))
        v_cap = math.sqrt(2.0 * self.decel * dq_left)
        if v_norm > v_cap and v_norm > 1e-9:
            desired *= v_cap / v_norm

        self.move(desired, self.max_acceleration, dt)

    # ================================================== 제어 루프
    def control(self):
        now = time.monotonic()
        dt = min(now - self.last_tick, 2.0 * self.period)
        self.last_tick = now

        if self.state_time is None or now - self.state_time >= TIMEOUT:
            self.reset()
            self.get_logger().warn('Waiting for fresh /robot_state', throttle_duration_sec=1.0)
            return

        detail = ''
        if self.marker is None or now - self.marker_time >= TIMEOUT:
            self.centered = self.at_distance = False
            self.brake(dt)
            status = 'marker_lost'
        else:
            angle, gain, self.centered, text = self.center_error()
            distance = math.hypot(*self.marker)
            dist_eff, dist_w, self.at_distance = self.distance_terms(
                distance - self.target_distance)
            detail = (f' | error={text} | distance={distance:.3f} m '
                      f'({"RS" if self.depth_used else "ArUco"})')

            if angle is None:
                self.brake(dt)
                status = 'invalid_projection'
            elif self.centered and self.at_distance:
                self.brake(dt)
                status = 'aligned'
            else:
                self.track(angle, gain, dist_eff, dist_w, dt)
                status = 'tracking_pixel' if self.camera else 'tracking_pose'

        q_des = [self.wrap(a) for a in self.target]
        if self.enabled:
            msg = CMD()
            msg.q1des, msg.q2des = float(q_des[0]), float(q_des[1])
            self.pub.publish(msg)

        self.get_logger().info(
            f'{status}{detail} | v=[{self.velocity[0]:+.2f}, {self.velocity[1]:+.2f}] | '
            f'q1des={q_des[0]:.3f} rad | q2des={q_des[1]:.3f} rad',
            throttle_duration_sec=0.2)

    def wrap(self, angle):
        if self.angle_mode == 'unsigned':
            return angle % math.tau
        if self.angle_mode == 'signed':
            return (angle + math.pi) % math.tau - math.pi
        return angle


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CenterAlign()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()#!/usr/bin/env python3
"""
center_align.py  -  twolink 마커 중앙 정렬 + 거리 유지 노드

사용 : 기존 center_align 파일을 이 파일로 교체 (노드명·토픽·파라미터·main() 동일)

구독 : /aruco/poses (Pose) 또는 /aruco/pose (PoseStamped)   마커 위치 (카메라 좌표)
       camera_info, aligned depth                         픽셀 오차, RealSense 거리
       /robot_state (XYpos)                               실제 관절각
발행 : /des_value (CMD)                                    목표 관절각

제어 : 관측 자코비안 + 거리행 가중 DLS
       → smoothstep 소프트 데드밴드 → 감속거리 속도 제한 → 가속도 / 선행오차 제한
"""

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from twolink_msgs.msg import CMD, XYpos

# ---------------------------------------------------------------- 기구학
L1 = 0.143                          # 아래축 → 윗축 [m]
L2 = 0.115                          # 윗축 → 카메라 렌즈 [m]
Q2_STRAIGHT = -0.03125476           # 일자로 폈을 때 qpos2 [rad]
AXIS_SIGN = np.array([-1.0, -1.0])  # 기구학(시계방향 +) ↔ 센서 부호

# ---------------------------------------------------------------- 고정 상수
TIMEOUT = 0.5                       # 마커 / 로봇 상태 타임아웃 [s]
DIST_HOLD, DIST_ENTER, DIST_EXIT = 0.005, 0.010, 0.015   # 거리 밴드 [m]

# ---------------------------------------------------------------- 실행 중 변경 가능한 파라미터
LIVE = {
    'enabled': True,
    'target_distance': 0.35,   # [m]
    'kp': 1.8,                 # 중앙 정렬 게인
    'distance_kp': 2.0,        # 거리 게인
    'damping': 0.08,           # DLS 감쇠
    'max_velocity': 0.70,      # [rad/s]
    'max_acceleration': 2.0,   # [rad/s²]
    'max_lead': 0.30,          # 목표각 - 실제각 최대 [rad]
    'decel': 1.5,              # 목표 접근 감속도 [rad/s²]
    'alpha_xy': 0.45,          # 마커 x, y EMA
    'alpha_z': 0.15,           # 마커 z EMA (ArUco 거리)
    'alpha_z_depth': 0.35,     # 마커 z EMA (RealSense 거리)
    'deadband_px': 3.0,        # 중앙 정지 [px]
    'center_exit_scale': 2.5,  # 재작동 = deadband × 2.5
    'center_soft_scale': 4.0,  # 100% 게인 = deadband × 4
    'use_depth_camera': True,
}


def check(p):
    """파라미터 유효성. 문제 있으면 사유 문자열, 없으면 None."""
    for k, v in p.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if not math.isfinite(v) or v <= 0.0:
            return f'{k} must be > 0'
        if k.startswith('alpha') and v > 1.0:
            return f'{k} must be <= 1'
    if not 1.0 < p['center_exit_scale'] < p['center_soft_scale']:
        return 'need 1 < center_exit_scale < center_soft_scale'
    return None


def observation_jacobian(q2_sensor, marker, shift):
    """센서 관절속도 → [마커 좌우 각속도, 거리 변화율]."""
    x, y, z = marker
    bend = AXIS_SIGN[1] * (q2_sensor - Q2_STRAIGHT)

    right = np.array([L1 * math.cos(bend) + L2, L2])
    forward = np.array([L1 * math.sin(bend), 0.0])

    dx = -right - z
    dz = -forward + x
    px = x + shift

    angle_row = (z * dx - px * dz) / (px * px + z * z)
    distance_row = -(x * right + z * forward) / math.hypot(x, y, z)
    return np.vstack((angle_row, distance_row)) * AXIS_SIGN


def smooth_ramp(value, zero_at, full_at):
    """|v| ≤ zero_at → 0, ≥ full_at → 1, 사이는 smoothstep."""
    v = abs(value)
    if v <= zero_at:
        return 0.0
    if v >= full_at:
        return 1.0
    t = (v - zero_at) / (full_at - zero_at)
    return t * t * (3.0 - 2.0 * t)


class CenterAlign(Node):

    def __init__(self):
        super().__init__('center_align')

        # ------------------------------------------------ 파라미터
        for name, default in LIVE.items():
            setattr(self, name, self.declare_parameter(name, default).value)
        self.period = self.declare_parameter('control_period', 0.02).value
        self.angle_mode = self.declare_parameter('command_angle_mode', 'continuous').value
        info_topic = self.declare_parameter(
            'camera_info_topic', '/camera/camera/color/camera_info').value
        depth_topic = self.declare_parameter(
            'depth_topic', '/camera/camera/aligned_depth_to_color/image_raw').value

        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('Invalid command_angle_mode')
        err = check({k: getattr(self, k) for k in LIVE})
        if err or self.period <= 0.0:
            raise ValueError(err or 'control_period must be > 0')

        # ------------------------------------------------ 상태
        self.camera = None        # (fx, cx, tx, center_x, fy, cy, w, h)
        self.depth = None         # (image, scale)
        self.depth_time = 0.0
        self.depth_used = False
        self.marker = None
        self.marker_time = None
        self.q = None
        self.last_raw = None
        self.state_time = None
        self.last_tick = time.monotonic()
        self.reset()

        # ------------------------------------------------ 통신
        mq = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Pose, '/aruco/poses', self.marker_cb, mq)
        self.create_subscription(PoseStamped, '/aruco/pose', lambda m: self.marker_cb(m.pose), mq)
        self.create_subscription(CameraInfo, info_topic, self.camera_cb, qos_profile_sensor_data)
        self.create_subscription(Image, depth_topic, self.depth_cb, qos_profile_sensor_data)
        self.create_subscription(XYpos, '/robot_state', self.robot_cb, qos_profile_sensor_data)
        self.pub = self.create_publisher(CMD, '/des_value', 10)

        self.create_timer(self.period, self.control)
        self.add_on_set_parameters_callback(self.on_param)

        self.get_logger().info(
            f'center_align | target={self.target_distance:.2f} m | '
            f'vmax={self.max_velocity:.2f} rad/s | depth={self.use_depth_camera} | '
            f'enabled={self.enabled}')

    def reset(self):
        self.target = None
        self.velocity = np.zeros(2)
        self.centered = False
        self.at_distance = False

    # ================================================== 파라미터 실시간 변경
    def on_param(self, params):
        new = {p.name: (float(p.value) if isinstance(p.value, int)
                        and not isinstance(p.value, bool) else p.value)
               for p in params if p.name in LIVE}
        err = check({**{k: getattr(self, k) for k in LIVE}, **new})
        if err:
            return SetParametersResult(successful=False, reason=err)
        for k, v in new.items():
            setattr(self, k, v)
            self.get_logger().info(f'파라미터 변경: {k} = {v}')
        return SetParametersResult(successful=True)

    # ================================================== 콜백
    def camera_cb(self, msg):
        fx, cx, tx, fy, cy = msg.p[0], msg.p[2], msg.p[3], msg.p[5], msg.p[6]
        if msg.width <= 0 or fx <= 0 or fy <= 0 or not all(
                math.isfinite(v) for v in (fx, cx, tx, fy, cy)):
            self.camera = None
            return
        self.camera = (fx, cx, tx, (msg.width - 1) / 2.0, fy, cy, msg.width, msg.height)

    def depth_cb(self, msg):
        """정렬 깊이 영상 (cv_bridge 없이 numpy 변환)."""
        kind = {'16UC1': ('u2', 0.001), '32FC1': ('f4', 1.0)}.get(msg.encoding)
        if kind is None:
            return
        dtype = ('>' if msg.is_bigendian else '<') + kind[0]
        try:
            img = np.frombuffer(msg.data, dtype=dtype)
            img = img.reshape(msg.height, msg.step // img.itemsize)[:, :msg.width]
        except ValueError:
            return
        self.depth = (img, kind[1])
        self.depth_time = time.monotonic()

    def robot_cb(self, msg):
        raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if not np.isfinite(raw).all():
            return
        now = time.monotonic()
        if self.last_raw is None:
            self.q = raw.copy()
            self.get_logger().info(
                f'시작 각도 | 아래축={math.degrees(raw[0]):.2f}도 | '
                f'윗축={math.degrees(raw[1]):.2f}도')
        else:
            self.q += (raw - self.last_raw + math.pi) % math.tau - math.pi   # 1바퀴 경계 연속화
        if self.state_time is None or now - self.state_time >= TIMEOUT:
            self.reset()
        self.last_raw = raw
        self.state_time = now

    def marker_cb(self, msg):
        raw = (msg.position.x, msg.position.y, msg.position.z)
        if not all(math.isfinite(v) for v in raw) or raw[2] <= 0.0:
            return
        now = time.monotonic()

        # 방향은 ArUco, 거리는 RealSense 깊이로 보정
        rs_z = self.realsense_depth(raw, now)
        self.depth_used = rs_z is not None
        if self.depth_used:
            s = rs_z / raw[2]
            raw = (raw[0] * s, raw[1] * s, rs_z)

        if self.marker is None or now - self.marker_time >= TIMEOUT:
            self.marker = raw
        else:
            a, az = self.alpha_xy, (self.alpha_z_depth if self.depth_used else self.alpha_z)
            ox, oy, oz = self.marker
            self.marker = (a * raw[0] + (1 - a) * ox,
                           a * raw[1] + (1 - a) * oy,
                           az * raw[2] + (1 - az) * oz)
        self.marker_time = now

    def realsense_depth(self, raw, now):
        """마커 중심 7x7 깊이 중앙값 [m], 사용 불가면 None."""
        if (not self.use_depth_camera or self.depth is None or self.camera is None
                or now - self.depth_time > TIMEOUT):
            return None
        x, y, z = raw
        fx, cx, tx, _, fy, cy, w, h = self.camera
        img, scale = self.depth
        if img.shape != (h, w):
            return None
        u = int(round(cx + (fx * x + tx) / z))
        v = int(round(cy + fy * y / z))
        if not (0 <= u < w and 0 <= v < h):
            return None
        roi = img[max(0, v - 3):v + 4, max(0, u - 3):u + 4].astype(np.float64) * scale
        valid = roi[np.isfinite(roi) & (roi > 0.10) & (roi < 3.0)]
        return float(np.median(valid)) if valid.size >= 5 else None

    # ================================================== 오차
    def center_error(self):
        """반환: (각도 오차 rad | None, 소프트 게인, 중앙 여부, 로그 문자열)."""
        x, _, z = self.marker
        if self.camera is None:
            angle = error = math.atan2(x, z)
            enter = math.radians(0.4)
            text = f'{math.degrees(angle):+.2f} deg'
        else:
            fx, cx, tx, center_x = self.camera[:4]
            image_x = cx + (fx * x + tx) / z
            error = image_x - center_x
            if not math.isfinite(error):
                return None, 0.0, False, 'invalid'
            angle = math.atan2(image_x - cx, fx) - math.atan2(center_x - cx, fx)
            enter = self.deadband_px
            text = f'{error:+.1f} px'

        # 정지 중이면 재작동 경계부터, 이동 중이면 정지 경계까지 게인 0 (히스테리시스)
        zero_at = enter * (self.center_exit_scale if self.centered else 1.0)
        gain = smooth_ramp(error, zero_at, enter * self.center_soft_scale)
        return angle, gain, abs(error) <= zero_at, text

    def distance_terms(self, e):
        """반환: (유효 오차, 거리행 가중치, 거리 도달 여부)."""
        at_distance = abs(e) <= (DIST_EXIT if self.at_distance else DIST_ENTER)
        effective = math.copysign(max(0.0, abs(e) - DIST_HOLD), e)   # 밴드 안쪽 0.5cm 목표
        weight = smooth_ramp(e, DIST_HOLD, DIST_ENTER)                 # 0.5→1.0cm 에서 0→1
        return effective, weight, at_distance

    # ================================================== 운동 생성
    def move(self, desired, accel, dt):
        """속도 → 목표각 적분 (비율 유지 속도·가속도 제한, 선행 오차 제한)."""
        if self.target is None:
            self.target = self.q.copy()

        desired = desired / max(1.0, np.max(np.abs(desired)) / self.max_velocity)
        change = desired - self.velocity
        self.velocity += change / max(1.0, np.max(np.abs(change)) / max(accel * dt, 1e-9))
        if not np.any(desired) and np.max(np.abs(self.velocity)) < 1e-4:
            self.velocity.fill(0.0)

        lead = self.target + self.velocity * dt - self.q
        self.target = self.q + np.clip(lead, -self.max_lead, self.max_lead)

    def brake(self, dt):
        """decel 감속도로 부드럽게 정지 (목표각을 실제각으로 되돌리지 않음)."""
        if self.target is None:
            self.target = self.q.copy()
        if np.any(self.velocity):
            self.move(np.zeros(2), self.decel, dt)

    def track(self, angle, angle_gain, dist_eff, dist_w, dt):
        shift = self.camera[2] / self.camera[0] if self.camera else 0.0
        J = observation_jacobian(self.q[1], self.marker, shift)

        # 거리행 가중 DLS: 거리가 맞을수록 각도만 푸는 식으로 연속 전환
        W = np.diag([1.0, dist_w])
        Jw = W @ J
        A = Jw @ Jw.T + self.damping ** 2 * np.eye(2)
        solve = lambda r: Jw.T @ np.linalg.solve(A, W @ r)    # noqa: E731

        desired = solve(np.array([-self.kp * angle * angle_gain,
                                  -self.distance_kp * dist_eff]))

        # 감속거리 제한: |v| ≤ √(2·decel·|남은 Δq|) → 목표 직전 일정 감속도로 정지
        dq_left = float(np.linalg.norm(solve(np.array([-angle * angle_gain, -dist_eff]))))
        v_norm = float(np.linalg.norm(desired))
        v_cap = math.sqrt(2.0 * self.decel * dq_left)
        if v_norm > v_cap and v_norm > 1e-9:
            desired *= v_cap / v_norm

        self.move(desired, self.max_acceleration, dt)

    # ================================================== 제어 루프
    def control(self):
        now = time.monotonic()
        dt = min(now - self.last_tick, 2.0 * self.period)
        self.last_tick = now

        if self.state_time is None or now - self.state_time >= TIMEOUT:
            self.reset()
            self.get_logger().warn('Waiting for fresh /robot_state', throttle_duration_sec=1.0)
            return

        detail = ''
        if self.marker is None or now - self.marker_time >= TIMEOUT:
            self.centered = self.at_distance = False
            self.brake(dt)
            status = 'marker_lost'
        else:
            angle, gain, self.centered, text = self.center_error()
            distance = math.hypot(*self.marker)
            dist_eff, dist_w, self.at_distance = self.distance_terms(
                distance - self.target_distance)
            detail = (f' | error={text} | distance={distance:.3f} m '
                      f'({"RS" if self.depth_used else "ArUco"})')

            if angle is None:
                self.brake(dt)
                status = 'invalid_projection'
            elif self.centered and self.at_distance:
                self.brake(dt)
                status = 'aligned'
            else:
                self.track(angle, gain, dist_eff, dist_w, dt)
                status = 'tracking_pixel' if self.camera else 'tracking_pose'

        q_des = [self.wrap(a) for a in self.target]
        if self.enabled:
            msg = CMD()
            msg.q1des, msg.q2des = float(q_des[0]), float(q_des[1])
            self.pub.publish(msg)

        self.get_logger().info(
            f'{status}{detail} | v=[{self.velocity[0]:+.2f}, {self.velocity[1]:+.2f}] | '
            f'q1des={q_des[0]:.3f} rad | q2des={q_des[1]:.3f} rad',
            throttle_duration_sec=0.2)

    def wrap(self, angle):
        if self.angle_mode == 'unsigned':
            return angle % math.tau
        if self.angle_mode == 'signed':
            return (angle + math.pi) % math.tau - math.pi
        return angle


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CenterAlign()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
