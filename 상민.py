import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from twolink_msgs.msg import CMD, XYpos


L1 = 0.143
L2 = 0.115
Q2_STRAIGHT = -0.03125476

AXIS_SIGN = np.array([-1.0, -1.0])


def observation_jacobian(q2_sensor, marker, projection_shift):
    """센서 기준 관절 속도를 마커의 좌우 각속도와 거리 변화율로 변환."""

    x, y, z = marker

    bend = AXIS_SIGN[1] * (q2_sensor - Q2_STRAIGHT)

    right = np.array([
        L1 * math.cos(bend) + L2,
        L2
    ])

    forward = np.array([
        L1 * math.sin(bend),
        0.0
    ])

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

        self.enabled = self.declare_parameter(
            'enabled', False
        ).value

        self.period = self.declare_parameter(
            'control_period', 0.02
        ).value

        self.target_distance = self.declare_parameter(
            'target_distance', 0.35
        ).value

        # ==========================================
        # Fixed 2x2 weighted DLS parameters
        # ==========================================
        self.kp = self.declare_parameter(
            'kp', 2.2
        ).value

        self.distance_kp = self.declare_parameter(
            'distance_kp', 2.5
        ).value

        # Damping for the observation Jacobian.
        self.damping = self.declare_parameter('damping', 0.05).value
        # Keep a weak distance constraint near the target, strengthen it smoothly.
        self.distance_weight_min = self.declare_parameter(
            'distance_weight_min', 0.35
        ).value
        self.distance_weight_full_error = self.declare_parameter(
            'distance_weight_full_error', 0.04
        ).value

        # Limit the distance-induced Q1 speed, as in the direct controller.
        self.max_dist_vel = self.declare_parameter(
            'max_dist_vel', 0.35
        ).value

        self.max_velocity = self.declare_parameter(
            'max_velocity', 0.95
        ).value

        self.max_acceleration = self.declare_parameter(
            'max_acceleration', 2.5
        ).value

        self.max_lead = self.declare_parameter(
            'max_lead', 0.20
        ).value

        self.deadband_px = self.declare_parameter(
            'deadband_px', 3.0
        ).value

        self.alpha_xy = self.declare_parameter(
            'alpha_xy', 0.30
        ).value

        self.alpha_z = self.declare_parameter(
            'alpha_z', 0.15
        ).value

        self.center_exit_scale = self.declare_parameter(
            'center_exit_scale', 1.8
        ).value

        self.center_soft_scale = self.declare_parameter(
            'center_soft_scale', 3.0
        ).value

        self.angle_mode = self.declare_parameter(
            'command_angle_mode', 'continuous'
        ).value

        camera_topic = self.declare_parameter(
            'camera_info_topic', '/camera/camera_info'
        ).value

        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('Invalid command_angle_mode')

        for name in (
            'period',
            'target_distance',
            'kp',
            'distance_kp',
            'max_dist_vel',
            'damping',
            'distance_weight_full_error',
            'max_velocity',
            'max_acceleration',
            'max_lead',
            'deadband_px',
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f'{name} must be finite and positive')

        if not math.isfinite(self.distance_weight_min) or not (0.0 < self.distance_weight_min <= 1.0):
            raise ValueError('distance_weight_min must be in (0, 1]')
        if self.distance_weight_full_error <= 0.012:
            raise ValueError('distance_weight_full_error must exceed 0.012 m')

        for name in ('alpha_xy', 'alpha_z'):
            value = getattr(self, name)
            if not math.isfinite(value) or not (0.0 < value <= 1.0):
                raise ValueError(f'{name} must be in (0, 1]')

        if (
            not math.isfinite(self.center_exit_scale)
            or not math.isfinite(self.center_soft_scale)
            or not (1.0 < self.center_exit_scale <= self.center_soft_scale)
        ):
            raise ValueError('Invalid center scales')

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

        self.create_subscription(
            Pose,
            '/aruco/poses',
            self.marker_cb,
            marker_qos,
        )

        self.create_subscription(
            CameraInfo,
            camera_topic,
            self.camera_cb,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            XYpos,
            '/robot_state',
            self.robot_cb,
            qos_profile_sensor_data,
        )

        self.publisher = self.create_publisher(
            CMD,
            '/des_value',
            10,
        )

        self.create_timer(
            self.period,
            self.control,
        )

        self.get_logger().info(
            f'center_align [Fixed 2x2 Weighted DLS] started | '
            f'period={self.period:.3f} s | '
            f'target={self.target_distance:.2f} m | '
            f'enabled={self.enabled}'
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
        raw = (
            msg.position.x,
            msg.position.y,
            msg.position.z,
        )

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
                f'시작 각도 | '
                f'아래축={math.degrees(raw[0]):.2f}도 | '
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

    def soft_center_gain(self, error, enter, soft):
        error = abs(error)
        if error <= enter:
            return 0.0
        if error >= soft:
            return 1.0

        t = (error - enter) / (soft - enter)
        return t * t * (3.0 - 2.0 * t)

    def tracking_error(self):
        x, _, z = self.marker
        scale = self.center_exit_scale if self.centered else 1.0

        if self.camera is None:
            angle = math.atan2(x, z)
            enter = math.radians(0.4)
            exit_band = enter * scale
            soft_band = enter * self.center_soft_scale

            centered = abs(angle) <= exit_band
            gain = self.soft_center_gain(angle, enter, soft_band)
            effective_angle = 0.0 if centered else angle * gain

            return effective_angle, centered, f'{math.degrees(angle):+.2f} deg'

        fx, cx, tx, center_x = self.camera
        image_x = cx + (fx * x + tx) / z
        pixel_error = image_x - center_x

        if not math.isfinite(pixel_error):
            return None, False, 'invalid'

        angle = (
            math.atan2(image_x - cx, fx)
            - math.atan2(center_x - cx, fx)
        )

        enter = self.deadband_px
        exit_band = enter * scale
        soft_band = enter * self.center_soft_scale

        centered = abs(pixel_error) <= exit_band
        gain = self.soft_center_gain(pixel_error, enter, soft_band)
        effective_angle = 0.0 if centered else angle * gain

        return effective_angle, centered, f'{pixel_error:+.1f} px'

    def brake(self, dt, fast=True):
        if self.target is None:
            self.target = self.q.copy()

        if not np.any(self.velocity):
            return

        max_change = (1.5 if fast else 1.0) * self.max_acceleration * dt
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

    def solve_tracking_velocity(self, angle_error, distance_error):
        # Both observation rows are retained on every call (no 1x2 switch).
        shift = self.camera[2] / self.camera[0] if self.camera else 0.0
        jacobian = observation_jacobian(self.q[1], self.marker, shift)

        # Continuous distance deadband: no abrupt on/off at the outer hysteresis edge.
        dist_eff = math.copysign(
            max(0.0, abs(distance_error) - 0.012), distance_error
        )
        t = float(np.clip(
            (abs(distance_error) - 0.012)
            / (self.distance_weight_full_error - 0.012), 0.0, 1.0
        ))
        smooth = t * t * (3.0 - 2.0 * t)
        weight = self.distance_weight_min + (1.0 - self.distance_weight_min) * smooth

        rates = np.array([
            0.0 if self.centered else -self.kp * angle_error,
            -self.distance_kp * dist_eff,
        ])

        # Weighted damped least squares: Jw = W^(1/2) J.
        # Separate right hand sides keep the existing distance-Q1 speed limit
        # without clipping one joint independently and destroying coordination.
        row_scale = np.array([1.0, math.sqrt(weight)])
        jw = row_scale[:, None] * jacobian
        rhs = np.diag(row_scale * rates)
        components = jw.T @ np.linalg.solve(
            jw @ jw.T + self.damping**2 * np.eye(2), rhs
        )
        v_angle = components[:, 0]
        v_dist = components[:, 1]
        v_dist /= max(1.0, abs(v_dist[0]) / self.max_dist_vel)
        return v_angle + v_dist

    def track(self, angle_error, distance_error, dt):
        if self.target is None:
            self.target = self.q.copy()

        desired_velocity = self.solve_tracking_velocity(angle_error, distance_error)

        # 최대 속도 제한
        speed_scale = max(
            1.0,
            np.max(np.abs(desired_velocity)) / self.max_velocity,
        )
        desired_velocity /= speed_scale

        # 가속도 제한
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

            # Hysteresis is retained as a state indicator; distance command
            # uses the continuous 0.012 m deadband, not this flag.
            band = 0.020 if self.at_distance else 0.012
            self.at_distance = abs(distance_error) <= band

            detail = (
                f' | error={error_text}'
                f' | distance={distance:.3f} m'
            )

            if angle is None:
                self.brake(dt)
                status = 'invalid_projection'
            elif self.centered and abs(distance_error) <= 0.012:
                self.brake(dt, fast=False)
                status = 'aligned' if not np.any(self.velocity) else 'decelerating'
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
            f'q1des={q1_des:.3f} rad | '
            f'q2des={q2_des:.3f} rad | '
            f'v=[{self.velocity[0]:+.3f}, {self.velocity[1]:+.3f}] | '
            f'distance_band={self.at_distance}',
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
