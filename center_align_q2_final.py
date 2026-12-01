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
        self.enabled = self.declare_parameter('enabled', True).value
        self.period = self.declare_parameter('control_period', 0.02).value  # 기본 50Hz (기존 100Hz)
        self.target_distance = self.declare_parameter('target_distance', 0.35).value
        self.kp = self.declare_parameter('kp', 1.4).value
        self.distance_kp = self.declare_parameter('distance_kp', 0.8).value
        self.damping = self.declare_parameter('damping', 0.08).value
        self.max_velocity = self.declare_parameter('max_velocity', 0.60).value
        self.max_acceleration = self.declare_parameter('max_acceleration', 1.2).value
        self.max_lead = self.declare_parameter('max_lead', 0.25).value
        self.deadband_px = self.declare_parameter('deadband_px', 3.0).value
        self.alpha_xy = self.declare_parameter('alpha_xy', 0.35).value  # x,y EMA 필터
        self.alpha_z = self.declare_parameter('alpha_z', 0.15).value    # z(거리) EMA 필터
        # 신규: 각도 전용 ↔ 거리 동시 제어를 서서히 전환하는 시간 (초)
        self.task_blend_time = self.declare_parameter('task_blend_time', 0.20).value
        self.soft_center = self.declare_parameter('soft_center', False).value
        # Q2 속도 명령의 짧은 진동만 억제 (초). 0이면 기존 방식.
        self.q2_velocity_tau = self.declare_parameter('q2_velocity_tau', 0.08).value
        self.angle_mode = self.declare_parameter('command_angle_mode', 'continuous').value
        camera_topic = self.declare_parameter('camera_info_topic', '/camera/camera_info').value

        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('Invalid command_angle_mode')

        for name in (
            'period', 'target_distance', 'kp', 'distance_kp', 'damping',
            'max_velocity', 'max_acceleration', 'max_lead', 'deadband_px',
            'task_blend_time',
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')

        for name in ('alpha_xy', 'alpha_z'):
            value = getattr(self, name)
            if not math.isfinite(value) or not (0.0 < value <= 1.0):
                raise ValueError(f'{name} must be in (0, 1]')

        if not math.isfinite(self.q2_velocity_tau) or self.q2_velocity_tau < 0.0:
            raise ValueError('q2_velocity_tau must be finite and nonnegative')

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
            f'center_align started | period={self.period:.3f} s | '
            f'target={self.target_distance:.2f} m | enabled={self.enabled}'
        )

    def reset_tracking(self):
        self.target = None
        self.velocity = np.zeros(2)
        self.centered = False
        self.at_distance = False
        self.distance_mix = 0.0
        self.lead_limited = False
        self.q2_request_filtered = 0.0
        self.q2_request_raw = 0.0
        self.q2_cmd_velocity = 0.0
        self.lead_conflict = False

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
        scale = 1.5 if self.centered else 1.0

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

    def update_task_mix(self, goal, dt):
        # 작업공간 모드가 바뀌어도 속도 해를 한 번에 교체하지 않는다.
        step = dt / self.task_blend_time
        self.distance_mix = float(np.clip(
            self.distance_mix + np.clip(goal - self.distance_mix, -step, step),
            0.0, 1.0,
        ))

    def angular_rate(self, angle_error):
        if self.centered:
            return 0.0
        if not self.soft_center:
            return -self.kp * angle_error

        # 기존 3px(또는 pose 모드 0.4도) 진입 기준은 유지한다.
        # 데드밴드 근처에서만 각속도를 점진적으로 줄인다.
        if self.camera is None:
            edge = math.radians(0.4)
        else:
            fx, cx, _, center_x = self.camera
            center_ray = math.atan2(center_x - cx, fx)
            side = math.copysign(self.deadband_px, angle_error)
            edge = abs(math.atan2(center_x + side - cx, fx) - center_ray)

        edge = max(edge, 1e-9)
        # 진입 경계 직전에도 최소 25% 게인을 남겨 경계 밖 정체를 방지한다.
        scale = 0.25 + 0.75 * float(np.clip(
            (abs(angle_error) - edge) / edge, 0.0, 1.0
        ))
        return -self.kp * angle_error * scale

    def apply_velocity(self, desired_velocity, dt, braking=False):
        """속도 명령 평활화 → 가속도 제한 → 실제 발행 목표각 제한."""
        if dt <= 0.0:
            return

        desired = np.asarray(desired_velocity, dtype=float).copy()
        speed_scale = max(1.0, np.max(np.abs(desired)) / self.max_velocity)
        desired /= speed_scale
        self.q2_request_raw = float(desired[1])

        # Q1 요청은 그대로. Q2에만 시간 기반 저역통과 필터 적용.
        # 정지 요청은 필터를 우회해 감속 지연을 추가하지 않는다.
        if braking or self.q2_velocity_tau == 0.0:
            self.q2_request_filtered = float(desired[1])
        else:
            alpha = -math.expm1(-dt / self.q2_velocity_tau)
            self.q2_request_filtered += alpha * (
                desired[1] - self.q2_request_filtered
            )
        desired[1] = self.q2_request_filtered

        # 원래 두 관절 가속도 변화 비율을 유지하는 제한.
        change = desired - self.velocity
        max_change = self.max_acceleration * dt
        accel_scale = max(1.0, np.max(np.abs(change)) / max_change)
        self.velocity += change / accel_scale

        previous = self.target.copy()
        proposed = previous + self.velocity * dt
        lower = self.q - self.max_lead
        upper = self.q + self.max_lead
        self.lead_limited = bool(np.any((proposed < lower) | (proposed > upper)))

        # 발행 목표각을 기준으로 속도 제한도 함께 검사한다.
        # 피드백 때문에 기존 목표가 범위 밖이면 선행 제한을 우선한다.
        max_step = self.max_velocity * dt
        slew_lower = np.maximum(lower, previous - max_step)
        slew_upper = np.minimum(upper, previous + max_step)
        valid = slew_lower <= slew_upper
        self.lead_conflict = bool(np.any(~valid))
        target = np.clip(proposed, lower, upper)
        target[valid] = np.clip(proposed[valid], slew_lower[valid], slew_upper[valid])
        self.target = target
        self.q2_cmd_velocity = float((target[1] - previous[1]) / dt)

    def brake(self, dt):
        """정렬 완료/마커 소실 시 기존 가속도 한계 내에서 감속."""
        if self.target is None:
            self.target = self.q.copy()
        self.update_task_mix(0.0, dt)
        self.apply_velocity(np.zeros(2), dt, braking=True)

    def track(self, angle_error, distance_error, dt):
        if self.target is None:
            self.target = self.q.copy()

        shift = self.camera[2] / self.camera[0] if self.camera else 0.0
        jacobian = observation_jacobian(self.q[1], self.marker, shift)
        if not np.isfinite(jacobian).all():
            self.brake(dt)
            return

        # 1. 각도 전용 DLS 해 (원본 1x2 Jacobian)
        rate_ang = self.angular_rate(angle_error)
        # 거리 보정 중에는 중앙 데드밴드 안에서도 작은 방향 보정을
        # 연속적으로 적용해 Q2가 중앙 진입/이탈 때 반전을 반복하는 것을 줄인다.
        # 양쪽 목표를 만족하면 control()에서 기존대로 brake()를 호출한다.
        if self.centered and not self.at_distance:
            rate_ang = -self.kp * angle_error
        j_ang = jacobian[0:1, :]
        velocity_angle = j_ang.T @ np.linalg.solve(
            j_ang @ j_ang.T + self.damping**2 * np.eye(1),
            np.array([rate_ang]),
        )

        # 2. 각도 + 거리 DLS 해 (원본 2x2 Jacobian)
        dist_eff = math.copysign(
            max(0.0, abs(distance_error) - 0.010), distance_error
        )
        rates = np.array([
            rate_ang,
            0.0 if self.at_distance else -self.distance_kp * dist_eff,
        ])
        velocity_full = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + self.damping**2 * np.eye(2),
            rates,
        )

        # 3. 기존 거리 히스테리시스는 유지하되 모드 전환을 완만하게 한다.
        # mix=0: 각도 전용, mix=1: 각도+거리 제어.
        self.update_task_mix(0.0 if self.at_distance else 1.0, dt)
        desired_velocity = (
            (1.0 - self.distance_mix) * velocity_angle
            + self.distance_mix * velocity_full
        )
        if not np.isfinite(desired_velocity).all():
            self.brake(dt)
            return
        self.apply_velocity(desired_velocity, dt)

    def control(self):
        now = time.monotonic()
        dt = max(0.0, min(now - self.last_tick, 2.0 * self.period))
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
                status = ('aligned' if not np.any(self.velocity)
                          else 'decelerating')
            else:
                self.track(angle, distance_error, dt)
                status = 'tracking_pixel' if self.camera else 'tracking_pose'

        if self.lead_conflict:
            self.get_logger().warn(
                'Feedback moved outside slew/lead overlap; lead limit prioritized',
                throttle_duration_sec=1.0,
            )

        q1_des = self.command_angle(self.target[0])
        q2_des = self.command_angle(self.target[1])

        if self.enabled:
            msg = CMD()
            msg.q1des = float(q1_des)
            msg.q2des = float(q2_des)
            self.publisher.publish(msg)

        self.get_logger().info(
            f'{status}{detail} | '
            f'q1des={q1_des:.3f} rad | q2des={q2_des:.3f} rad | '
            f'v=[{self.velocity[0]:+.3f},{self.velocity[1]:+.3f}] | '
            f'Q2_actual={self.q[1]:.4f} | '
            f'Q2_error={self.target[1] - self.q[1]:+.4f} | '
            f'Q2_req={self.q2_request_raw:+.3f} | '
            f'Q2_cmd_v={self.q2_cmd_velocity:+.3f} | '
            f'mix={self.distance_mix:.2f} | lead_limited={self.lead_limited} | '
            f'lead_conflict={self.lead_conflict}',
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