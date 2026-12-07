#!/usr/bin/env python3
"""
center_align.py  -  마커 중앙 정렬 + 거리 유지 (일자 특이점 와리가리 방지 버전)

구독 : /aruco/poses (Pose, 카메라 좌표 마커 위치),  /robot_state (XYpos)
발행 : /des_value (CMD)
"""

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.node import Node
from twolink_msgs.msg import CMD, XYpos

# ---------------- 기구학 상수 ----------------
L1 = 0.143                          # 아래축 → 윗축 [m]
L2 = 0.115                          # 윗축 → 카메라 렌즈 [m]
Q2_STRAIGHT = -0.03125476           # 일자로 폈을 때 qpos2 [rad]
AXIS_SIGN = np.array([-1.0, -1.0])  # 기구학(시계방향 +) → 센서 부호


def jacobian(q2, marker):
    """
    센서 관절속도 [q1, q2] → [마커 좌우 각도 변화율, 거리 변화율]
    관절을 돌리면 렌즈가 right(좌우)·forward(전후)로 이동하고 카메라가 회전한다.
    """
    x, y, z = marker
    bend = AXIS_SIGN[1] * (q2 - Q2_STRAIGHT)            # 윗축 굽힘각

    right = np.array([L1 * math.cos(bend) + L2, L2])    # 각 관절 회전 시 렌즈 좌우 이동
    forward = np.array([L1 * math.sin(bend), 0.0])      # 각 관절 회전 시 렌즈 전후 이동

    dx = -right - z                                     # 카메라에서 본 마커 x 변화
    dz = -forward + x                                   # 카메라에서 본 마커 z 변화

    angle_row = (z * dx - x * dz) / (x * x + z * z)     # d(atan2(x, z)) [rad/rad]
    distance_row = -(x * right + z * forward) / math.hypot(x, y, z)  # [m/rad]
    return np.vstack((angle_row, distance_row)) * AXIS_SIGN


def soft_deadband(error, deadband):
    """데드밴드 이내면 0, 벗어나면 경계부터 0에서 연속적으로 증가."""
    if abs(error) <= deadband:
        return 0.0
    return math.copysign(abs(error) - deadband, error)


class CenterAlign(Node):

    def __init__(self):
        super().__init__('center_align')
        p = self.declare_parameter
        self.enabled = p('enabled', True).value
        self.target_distance = p('target_distance', 0.35).value   # [m]

        self.kp = p('kp', 2.2).value                              # 중앙 정렬 게인
        self.distance_kp = p('distance_kp', 3.0).value            # 거리 게인

        # 행별 DLS 감쇠 (damping_dist 0.045: 속도 확보 + 일자 근처 과속 방지)
        self.damping_angle = p('damping_angle', 0.12).value
        self.damping_dist = p('damping_dist', 0.045).value

        # 일자 특이점(bend=0) 보호 구간: 앞으로 뻗을 때(eff_dist > 0) 30°→8° 사이에서 부드럽게 감속·정지
        self.bend_min = math.radians(p('bend_min_deg', 8.0).value)
        self.bend_slow = math.radians(p('bend_slow_deg', 30.0).value)

        # 축별 속도·가속도 제한 [q1 아래축, q2 윗축(카메라)]
        self.max_velocity = np.array([p('max_velocity_q1', 1.4).value,
                                      p('max_velocity_q2', 1.7).value])        # [rad/s]
        self.max_acceleration = np.array([p('max_accel_q1', 5.5).value,
                                          p('max_accel_q2', 5.0).value])       # [rad/s²]
        self.max_lead = p('max_lead', 0.25).value                 # [rad]

        # 적응형 EMA (정지 시 노이즈 억제, 이동 시 빠른 추종)
        self.alpha_xy_min = p('alpha_xy_min', 0.20).value
        self.alpha_xy_max = p('alpha_xy_max', 0.55).value
        self.alpha_z_min = p('alpha_z_min', 0.15).value
        self.alpha_z_max = p('alpha_z_max', 0.40).value
        self.adaptive_scale = p('adaptive_scale', 0.02).value     # [m]

        # 명령 속도 LPF (위상 지연으로 인한 오버슈트를 막기 위해 가볍게 적용)
        self.vel_lpf = np.array([p('vel_lpf_q1', 0.70).value,
                                 p('vel_lpf_q2', 0.50).value])

        # 독립 소프트 데드밴드
        self.deadband_angle = math.radians(p('deadband_deg', 1.0).value)
        self.deadband_dist = p('deadband_dist', 0.015).value      # [m]

        # 명령 각도 표현: continuous(연속) | unsigned(0~2π) | signed(-π~π)
        self.angle_mode = p('command_angle_mode', 'continuous').value
        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('Invalid command_angle_mode')

        self.period = 0.02
        self.timeout = 0.5

        self.marker = None
        self.marker_time = 0.0
        self.q = None
        self.last_raw = None
        self.state_time = 0.0
        self.target = None
        self.desired_filt = np.zeros(2)
        self.velocity = np.zeros(2)

        self.create_subscription(Pose, '/aruco/poses', self.marker_cb, 10)
        self.create_subscription(XYpos, '/robot_state', self.robot_cb, 10)
        self.pub = self.create_publisher(CMD, '/des_value', 10)
        self.create_timer(self.period, self.control)
        self.get_logger().info(
            f'center_align | target={self.target_distance:.2f} m | enabled={self.enabled}')

    # ---------------- 콜백 ----------------
    def marker_cb(self, msg):
        raw = np.array([msg.position.x, msg.position.y, msg.position.z])
        if not np.all(np.isfinite(raw)) or raw[2] <= 0.0:
            return
        now = time.monotonic()

        if self.marker is None or now - self.marker_time > self.timeout:
            self.marker = raw
        else:
            delta = np.abs(raw - self.marker)
            blend = np.clip(delta / self.adaptive_scale, 0.0, 1.0)
            a_min = np.array([self.alpha_xy_min, self.alpha_xy_min, self.alpha_z_min])
            a_max = np.array([self.alpha_xy_max, self.alpha_xy_max, self.alpha_z_max])
            a = a_min + (a_max - a_min) * blend
            self.marker = a * raw + (1.0 - a) * self.marker
        self.marker_time = now

    def robot_cb(self, msg):
        raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if not np.all(np.isfinite(raw)):
            return
        if self.last_raw is None:
            self.q = raw.copy()
        else:
            self.q += (raw - self.last_raw + math.pi) % math.tau - math.pi
        self.last_raw = raw
        self.state_time = time.monotonic()

    # ---------------- 제어 ----------------
    def control(self):
        now = time.monotonic()
        if self.q is None or now - self.state_time > self.timeout:
            self.target = None
            self.desired_filt[:] = 0.0
            self.velocity[:] = 0.0
            return
        if self.target is None:
            self.target = self.q.copy()

        desired = np.zeros(2)
        status = 'marker_lost'
        q2_rel = (self.q[1] - Q2_STRAIGHT + math.pi) % math.tau - math.pi
        bend = AXIS_SIGN[1] * q2_rel
        dist_error = 0.0

        if self.marker is not None and now - self.marker_time <= self.timeout:
            x, _, z = self.marker
            angle_error = math.atan2(x, z)
            dist_error = float(np.linalg.norm(self.marker)) - self.target_distance

            eff_angle = soft_deadband(angle_error, self.deadband_angle)
            eff_dist = soft_deadband(dist_error, self.deadband_dist)

            # 일자(bend ≈ 0) 근처에서 더 뻗으려(eff_dist > 0) 할 때 특이점 통과 방지
            at_max_reach = False
            if eff_dist > 0.0:
                abs_bend = abs(bend)
                if abs_bend <= self.bend_min:
                    eff_dist = 0.0
                    at_max_reach = True
                elif abs_bend < self.bend_slow:
                    scale = (abs_bend - self.bend_min) / (self.bend_slow - self.bend_min)
                    eff_dist *= scale * scale

            if eff_angle == 0.0 and eff_dist == 0.0:
                status = 'max_reach' if at_max_reach else 'aligned'
            else:
                J = jacobian(self.q[1], self.marker)
                rate = np.array([-self.kp * eff_angle, -self.distance_kp * eff_dist])
                D = np.diag([self.damping_angle ** 2, self.damping_dist ** 2])
                desired = J.T @ np.linalg.solve(J @ J.T + D, rate)
                status = 'tracking'

        # 1) 축별 속도 제한
        desired /= max(1.0, float(np.max(np.abs(desired) / self.max_velocity)))

        # 2) 명령 속도 LPF
        self.desired_filt += self.vel_lpf * (desired - self.desired_filt)

        # 3) 축별 가속도 제한
        change = self.desired_filt - self.velocity
        self.velocity += change / max(
            1.0, float(np.max(np.abs(change) / (self.max_acceleration * self.period))))

        # 4) 목표각 적분 + 선행 오차 제한
        lead = self.target + self.velocity * self.period - self.q
        self.target = self.q + np.clip(lead, -self.max_lead, self.max_lead)

        if self.enabled:
            msg = CMD()
            msg.q1des, msg.q2des = (float(self.wrap(a)) for a in self.target)
            self.pub.publish(msg)

        self.get_logger().info(
            f'{status} | bend={math.degrees(bend):+5.1f}deg | derr={dist_error:+.3f}m | '
            f'v=[{self.velocity[0]:+.2f}, {self.velocity[1]:+.2f}]',
            throttle_duration_sec=0.5)

    def wrap(self, angle):
        """내부는 연속 각도로 계산하고, 보낼 때만 로봇이 받는 범위로 변환."""
        if self.angle_mode == 'unsigned':
            return angle % math.tau
        if self.angle_mode == 'signed':
            return (angle + math.pi) % math.tau - math.pi
        return angle


def main(args=None):
    rclpy.init(args=args)
    node = CenterAlign()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
