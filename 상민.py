#!/usr/bin/env python3
"""
center_align.py  -  마커 중앙 정렬 + 거리 유지 (간단 버전: EMA 필터 + 기구학)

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

    angle_row = (z * dx - x * dz) / (x * x + z * z)     # d(atan2(x, z))
    distance_row = -(x * right + z * forward) / math.hypot(x, y, z)
    return np.vstack((angle_row, distance_row)) * AXIS_SIGN


class CenterAlign(Node):

    def __init__(self):
        super().__init__('center_align')
        p = self.declare_parameter
        self.enabled = p('enabled', True).value
        self.target_distance = p('target_distance', 0.35).value   # [m]
        self.kp = p('kp', 3.0).value                              # 중앙 정렬 게인
        self.distance_kp = p('distance_kp', 2.5).value            # 거리 게인
        self.damping = p('damping', 0.08).value                   # DLS 감쇠 (특이점 보호)
        # 축별 속도·가속도 제한 [q1 아래축, q2 윗축(카메라)]
        #   중앙 정렬은 주로 윗축 회전으로 이루어지므로 윗축에 더 큰 여유를 줌
        self.max_velocity = np.array([p('max_velocity_q1', 0.9).value,
                                      p('max_velocity_q2', 1.3).value])        # [rad/s]
        self.max_acceleration = np.array([p('max_accel_q1', 4.0).value,
                                          p('max_accel_q2', 6.0).value])       # [rad/s²]
        self.max_lead = p('max_lead', 0.2).value                  # 목표각-실제각 최대 [rad]
        self.alpha_xy = p('alpha_xy', 0.6).value                 # EMA (좌우)
        self.alpha_z = p('alpha_z', 0.35).value                    # EMA (거리)
        self.deadband_angle = math.radians(p('deadband_deg', 0.5).value)
        self.deadband_dist = p('deadband_dist', 0.01).value       # [m]
        self.restart_scale = p('restart_scale', 1.5).value        # 정지 후 재출발 = 데드밴드 × 이 값
        # 명령 각도 표현: continuous(연속) | unsigned(0~2π) | signed(-π~π)
        self.angle_mode = p('command_angle_mode', 'continuous').value
        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('Invalid command_angle_mode')

        self.period = 0.02
        self.timeout = 0.5

        self.marker = None          # EMA 필터된 마커 위치 (x, y, z)
        self.marker_time = 0.0
        self.q = None               # 연속 관절각 (센서 기준)
        self.last_raw = None
        self.state_time = 0.0
        self.target = None          # 명령 관절각
        self.velocity = np.zeros(2)
        self.holding = False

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

        # EMA 필터: 새 값 α, 이전 값 (1-α).  오래 끊겼으면 새 값으로 시작
        if self.marker is None or now - self.marker_time > self.timeout:
            self.marker = raw
        else:
            a = np.array([self.alpha_xy, self.alpha_xy, self.alpha_z])
            self.marker = a * raw + (1.0 - a) * self.marker
        self.marker_time = now

    def robot_cb(self, msg):
        raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if not np.all(np.isfinite(raw)):
            return
        if self.last_raw is None:
            self.q = raw.copy()
        else:
            self.q += (raw - self.last_raw + math.pi) % math.tau - math.pi   # 한 바퀴 경계 연속화
        self.last_raw = raw
        self.state_time = time.monotonic()

    # ---------------- 제어 ----------------
    def control(self):
        now = time.monotonic()
        if self.q is None or now - self.state_time > self.timeout:
            self.target = None
            self.velocity[:] = 0.0
            return
        if self.target is None:
            self.target = self.q.copy()

        desired = np.zeros(2)
        status = 'marker_lost'

        if self.marker is not None and now - self.marker_time <= self.timeout:
            x, _, z = self.marker
            angle_error = math.atan2(x, z)                          # 화면 중앙 대비 각도
            dist_error = float(np.linalg.norm(self.marker)) - self.target_distance

            # 데드밴드 + 히스테리시스 (정지 중엔 restart_scale 배를 넘어야 다시 움직임)
            k = self.restart_scale if self.holding else 1.0
            self.holding = (abs(angle_error) < k * self.deadband_angle
                            and abs(dist_error) < k * self.deadband_dist)

            if self.holding:
                status = 'aligned'
            else:
                # 목표 변화율 → DLS 역기구학 → 관절속도
                J = jacobian(self.q[1], self.marker)
                rate = np.array([-self.kp * angle_error, -self.distance_kp * dist_error])
                desired = J.T @ np.linalg.solve(J @ J.T + self.damping ** 2 * np.eye(2), rate)
                status = 'tracking'

        # 축별 속도 제한 (두 관절 비율 유지: 가장 많이 넘친 축 기준으로 함께 축소)
        desired /= max(1.0, np.max(np.abs(desired) / self.max_velocity))

        # 축별 가속도 제한 → 출발·정지 모두 부드럽게 (정지 시 목표각을 되돌리지 않음)
        change = desired - self.velocity
        self.velocity += change / max(1.0, np.max(np.abs(change) / (self.max_acceleration * self.period)))

        # 목표각 적분 + 선행 오차 제한 (모터가 뒤처져도 목표가 너무 앞서가지 않게)
        lead = self.target + self.velocity * self.period - self.q
        self.target = self.q + np.clip(lead, -self.max_lead, self.max_lead)

        if self.enabled:
            msg = CMD()
            msg.q1des, msg.q2des = (float(self.wrap(a)) for a in self.target)
            self.pub.publish(msg)

        self.get_logger().info(
            f'{status} | v=[{self.velocity[0]:+.2f}, {self.velocity[1]:+.2f}] | '
            f'q1des={self.target[0]:.3f} q2des={self.target[1]:.3f}',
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
