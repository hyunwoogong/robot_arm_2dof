#!/usr/bin/env python3
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from twolink_msgs.msg import CMD, XYpos


L1 = 0.143                 # 아래축 중심 → 윗축 중심 (m)
L2 = 0.115                 # 윗축 중심 → 카메라 렌즈 중심 (m)
Q2_STRAIGHT = -0.03125476  # 일자로 폈을 때 실제 qpos2 (rad)

# 기구학에서는 위에서 본 시계 방향을 양수로 정의.
# 실제 센서는 두 축 모두 시계 방향으로 돌리면 값이 감소.
AXIS_SIGN = np.array([-1.0, -1.0])  # [아래축, 윗축]


def observation_jacobian(q2_sensor, marker, projection_shift):
    """센서 기준 관절 속도를 마커의 좌우 각속도와 거리 변화율로 변환."""
    x, y, z = marker

    # 센서에서 읽은 윗축 각도 → 기구학 기준의 굽힘 각도
    bend = AXIS_SIGN[1] * (q2_sensor - Q2_STRAIGHT)

    # 기구학 기준으로 각 관절을 돌릴 때 렌즈가 이동하는 방향
    right = np.array([L1 * math.cos(bend) + L2, L2])
    forward = np.array([L1 * math.sin(bend), 0.0])

    # 카메라에서 관측되는 마커 좌표의 변화
    dx = -right - z
    dz = -forward + x

    projected_x = x + projection_shift
    angle_row = (
        (z * dx - projected_x * dz)
        / (projected_x**2 + z**2)
    )

    distance = math.hypot(x, y, z)
    distance_row = -(x * right + z * forward) / distance

    return np.vstack((angle_row, distance_row)) * AXIS_SIGN


class CenterAlign(Node):
    def __init__(self):
        super().__init__('center_align')

        self.timeout = 0.5

        # --- 제어 및 필터 파라미터 (실행 시 --ros-args -p 로 바로 튜닝 가능) ---
        self.enabled = self.declare_parameter('enabled', False).value
        self.period = self.declare_parameter('control_period', 0.02).value  # 기본 50Hz (기존 100Hz)
        self.target_distance = self.declare_parameter('target_distance', 0.35).value
        self.kp = self.declare_parameter('kp', 1.4).value
        self.distance_kp = self.declare_parameter('distance_kp', 1.5).value
        self.damping = self.declare_parameter('damping', 0.08).value
        self.max_velocity = self.declare_parameter('max_velocity', 0.45).value
        self.max_acceleration = self.declare_parameter('max_acceleration', 1.2).value
        self.max_lead = self.declare_parameter('max_lead', 0.20).value
        self.deadband_px = self.declare_parameter('deadband_px', 3.0).value
        self.alpha_xy = self.declare_parameter('alpha_xy', 0.45).value  # x,y EMA 필터
        self.center_exit_scale = self.declare_parameter('center_exit_scale', 2.5).value
        self.alpha_z = self.declare_parameter('alpha_z', 0.15).value    # z(거리) EMA 필터
        self.angle_mode = self.declare_parameter('command_angle_mode', 'continuous').value
        camera_topic = self.declare_parameter('camera_info_topic', '/camera/camera_info').value

        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('Invalid command_angle_mode')

        for name in (
            'period', 'target_distance', 'kp', 'distance_kp', 'damping',
            'max_velocity', 'max_acceleration', 'max_lead', 'deadband_px',
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')

        if not math.isfinite(self.center_exit_scale) or self.center_exit_scale <= 1.0:
            raise ValueError('center_exit_scale must be finite and > 1')

        for name in ('alpha_xy', 'alpha_z'):
            value = getattr(self, name)
            if not math.isfinite(value) or not (0.0 < value <= 1.0):
                raise ValueError(f'{name} must be in (0, 1]')

        self.camera = None
        self.marker = None
        self.marker_time = None
        self.state_time = None

        self.q = None
        self.last_raw = None
        self.last_tick = time.monotonic()
        self.reset_tracking()

        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.create_subscription(Pose, '/aruco/poses', self.marker_cb, marker_qos)
        self.create_subscription(
            CameraInfo, camera_topic, self.camera_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            XYpos, '/robot_state', self.robot_cb, qos_profile_sensor_data
        )
        self.publisher = self.create_publisher(CMD, '/des_value', 10)
        self.create_timer(self.period, self.control)

        self.get_logger().info(
            f'center_align [EMA + fixed 2x2 DLS] started | period={self.period:.3f} s | '
            f'target={self.target_distance:.2f} m | enabled={self.enabled}'
        )

    def reset_tracking(self):
        self.target = None
        self.velocity = np.zeros(2)
        self.centered = False
        self.at_distance = False

    def camera_cb(self, msg):
        fx, cx, tx = msg.p[0], msg.p[2], msg.p[3]
        if (
            msg.width <= 0
            or fx <= 0
            or not all(math.isfinite(v) for v in (fx, cx, tx))
        ):
            self.camera = None
            return

        center_x = (msg.width - 1) / 2.0
        self.camera = (fx, cx, tx, center_x)

    def marker_cb(self, msg):
        raw = (msg.position.x, msg.position.y, msg.position.z)

        # 모션 블러 등으로 1~2프레임 빈 좌표(z<=0)가 들어와도 즉시 급정지하지 않고 무시.
        # 실제로 마커가 사라지면 control()의 timeout(0.5초)이 부드럽게 감속 정지시킴.
        if not all(math.isfinite(v) for v in raw) or raw[2] <= 0.0:
            return

        now = time.monotonic()
        timed_out = (
            self.marker_time is None
            or now - self.marker_time >= self.timeout
        )

        if timed_out or self.marker is None:
            self.marker = raw
        else:
            # EMA 저역통과 필터 (특히 노이즈가 큰 z축을 강하게 평활화)
            ox, oy, oz = self.marker
            self.marker = (
                self.alpha_xy * raw[0] + (1.0 - self.alpha_xy) * ox,
                self.alpha_xy * raw[1] + (1.0 - self.alpha_xy) * oy,
                self.alpha_z * raw[2] + (1.0 - self.alpha_z) * oz,
            )

        self.marker_time = now

    def robot_cb(self, msg):
        raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if not np.isfinite(raw).all():
            return

        now = time.monotonic()
        if self.last_raw is None:
            self.q = raw.copy()
            self.get_logger().info(
                f'시작 각도 | 아래축={math.degrees(raw[0]):.2f}도 | '
                f'윗축={math.degrees(raw[1]):.2f}도'
            )
        else:
            delta = (raw - self.last_raw + math.pi) % math.tau - math.pi
            self.q += delta

        if self.state_time is None or now - self.state_time >= self.timeout:
            self.reset_tracking()

        self.last_raw = raw
        self.state_time = now

    def command_angle(self, angle):
        if self.angle_mode == 'unsigned':
            return angle % math.tau
        if self.angle_mode == 'signed':
            return (angle + math.pi) % math.tau - math.pi
        return angle

    def tracking_error(self):
        x, _, z = self.marker
        scale = self.center_exit_scale if self.centered else 1.0

        if self.camera is None:
            angle = math.atan2(x, z)
            centered = abs(angle) <= math.radians(0.4 * scale)
            return angle, centered, f'{math.degrees(angle):+.2f} deg'

        fx, cx, tx, center_x = self.camera
        image_x = cx + (fx * x + tx) / z
        pixel_error = image_x - center_x

        if not math.isfinite(pixel_error):
            return None, False, 'invalid'

        angle = math.atan2(image_x - cx, fx) - math.atan2(center_x - cx, fx)
        centered = abs(pixel_error) <= self.deadband_px * scale
        return angle, centered, f'{pixel_error:+.1f} px'

    def brake(self, dt):
        """속도를 0으로 급정지시키지 않고 가속도 제한 내에서 부드럽게 감속 정지."""
        if self.target is None:
            self.target = self.q.copy()

        if not np.any(self.velocity):
            return

        max_change = self.max_acceleration * dt
        change = -self.velocity
        if max_change > 0.0:
            scale = max(1.0, np.max(np.abs(change)) / max_change)
            self.velocity += change / scale
            if np.max(np.abs(self.velocity)) < 1e-4:
                self.velocity.fill(0.0)
        else:
            self.velocity.fill(0.0)

        lead = self.target + self.velocity * dt - self.q
        self.target = self.q + np.clip(lead, -self.max_lead, self.max_lead)

    def track(self, angle_error, distance_error, dt):
        if self.target is None:
            self.target = self.q.copy()

        shift = self.camera[2] / self.camera[0] if self.camera else 0.0
        jacobian = observation_jacobian(self.q[1], self.marker, shift)

        # 항상 2x2 관측 Jacobian 사용. P 제어 외에 별도 가중치/모드 전환 없음.
        rates = np.array([
            0.0 if self.centered else -self.kp * angle_error,
            0.0 if self.at_distance else -self.distance_kp * distance_error,
        ])
        desired_velocity = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + self.damping**2 * np.eye(2),
            rates,
        )

        # 두 관절 속도 비율 유지하며 최대 속도 제한
        speed_scale = max(
            1.0, np.max(np.abs(desired_velocity)) / self.max_velocity
        )
        desired_velocity /= speed_scale

        # 비율 유지 가속도 제한
        change = desired_velocity - self.velocity
        max_change = self.max_acceleration * dt
        if max_change > 0.0:
            accel_scale = max(1.0, np.max(np.abs(change)) / max_change)
            self.velocity += change / accel_scale

        # 선행 오차 제한
        lead = self.target + self.velocity * dt - self.q
        self.target = self.q + np.clip(lead, -self.max_lead, self.max_lead)

    def control(self):
        now = time.monotonic()
        dt = min(now - self.last_tick, 2.0 * self.period)
        self.last_tick = now

        if self.state_time is None or now - self.state_time >= self.timeout:
            self.reset_tracking()
            self.get_logger().warn(
                'Waiting for fresh /robot_state',
                throttle_duration_sec=1.0,
            )
            return

        detail = ''
        if self.marker is None or now - self.marker_time >= self.timeout:
            self.centered = False
            self.at_distance = False
            self.brake(dt)
            status = 'marker_lost'
        else:
            angle, self.centered, error_text = self.tracking_error()

            distance = math.hypot(*self.marker)
            distance_error = distance - self.target_distance

            # 목표 거리 ±1.0cm 진입 정지 / ±1.5cm 이탈 재개
            band = 0.015 if self.at_distance else 0.010
            self.at_distance = abs(distance_error) <= band
            detail = f' | error={error_text} | distance={distance:.3f} m'

            if angle is None:
                self.brake(dt)
                status = 'invalid_projection'
            elif self.centered and self.at_distance:
                self.brake(dt)
                status = 'aligned'
            else:
                self.track(angle, distance_error, dt)
                status = 'tracking_pixel' if self.camera else 'tracking_pose'

        q1_des = self.command_angle(self.target[0])
        q2_des = self.command_angle(self.target[1])

        if self.enabled:
            msg = CMD()
            msg.q1des = float(q1_des)
            msg.q2des = float(q2_des)
            self.publisher.publish(msg)

        self.get_logger().info(
            f'{status}{detail} | '
            f'q1des={q1_des:.3f} rad | q2des={q2_des:.3f} rad',
            throttle_duration_sec=0.2,
        )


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
