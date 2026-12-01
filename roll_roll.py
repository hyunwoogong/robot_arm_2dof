import math
import time
from collections import deque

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


# ======================================================================
# 변경 요약 (원본 대비)
#  A. 정지 방식: hold 시 속도 즉시 0 / 목표각을 실측각으로 되돌리기 제거
#     → 가속도·저크 제한 안에서 감속, 목표각은 항상 연속
#     마커 1~2 프레임 누락은 예측으로 이어가고, 오래 끊길 때만 부드럽게 정지
#  B. 소프트 데드밴드: 경계에서 0 ↔ kp 로 끊기지 않고 게인이 연속적으로 감소
#  C. 프레임 사이 예측: 촬영 이후 로봇이 움직인 만큼 J·Δq 를 반영해 100 Hz 로 오차 갱신
#     (카메라 30 Hz 계단 → 연속 곡선)
#  D. 추정 필터 + 피드포워드: 로봇 자기운동을 뺀 마커 변화만 alpha-beta 로 추정,
#     추정된 마커 속도를 상쇄하는 관절속도를 미리 더함
#  E. 저크 제한(S-커브): 가속도도 연속적으로 변하게 함
#  F. 진단 로그: 마커/상태 수신 주기, 명령 선행량
# ======================================================================


def observation_jacobian(q2_sensor, marker, projection_shift):
    """센서 기준 관절 속도를 마커의 좌우 각속도와 거리 변화율로 변환. (원본 그대로)"""
    x, y, z = marker

    bend = AXIS_SIGN[1] * (q2_sensor - Q2_STRAIGHT)

    right = np.array([L1 * math.cos(bend) + L2, L2])
    forward = np.array([L1 * math.sin(bend), 0.0])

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


def damped_solve(jacobian, vector, damping=0.025):
    """Damped least squares: J⁺·v (원본과 같은 감쇠)."""
    return jacobian.T @ np.linalg.solve(
        jacobian @ jacobian.T + damping**2 * np.eye(2), vector
    )


def scale_to_limit(vector, limit):
    """두 관절의 비율을 유지하며 최대 성분을 limit 이하로."""
    peak = float(np.max(np.abs(vector)))
    if limit > 0 and peak > limit:
        return vector * (limit / peak)
    return vector


def soft_error(error, band):
    """
    소프트 데드밴드: e·e²/(e²+b²)
    |e| ≫ b 이면 ≈ e, |e| ≪ b 이면 ≈ e³/b² → 0 근처에서 부드럽게 줄어듦.
    하드 데드밴드처럼 경계에서 명령이 0 ↔ kp·e 로 튀지 않는다.
    """
    e2 = error * error
    return error * e2 / (e2 + band * band)


class CenterAlign(Node):
    def __init__(self):
        super().__init__('center_align')

        self.period = 0.01  # 10ms, 100Hz
        self.timeout = 0.5

        self.enabled = self.declare_parameter('enabled', True).value
        self.target_distance = self.declare_parameter(
            'target_distance', 0.35
        ).value
        self.kp = self.declare_parameter('kp', 2.0).value
        self.distance_kp = self.declare_parameter('distance_kp', 1.5).value
        self.max_velocity = self.declare_parameter('max_velocity', 0.4).value
        self.max_acceleration = self.declare_parameter(
            'max_acceleration', 2.0
        ).value
        self.deadband_px = self.declare_parameter('deadband_px', 2.0).value
        self.angle_mode = self.declare_parameter(
            'command_angle_mode', 'continuous'
        ).value
        camera_topic = self.declare_parameter(
            'camera_info_topic', '/camera/camera_info'
        ).value

        # ---------- 추가 파라미터 (기본값으로 동작, 입력 불필요) ----------
        # 저크 제한 [rad/s³]: 0.1 s 만에 최대 가속도 도달
        self.max_jerk = self.declare_parameter('max_jerk', 20.0).value
        # 영상 촬영 → /aruco/poses 수신 지연 가정 [s]
        self.camera_latency = self.declare_parameter('camera_latency', 0.06).value
        # 영상이 끊겨도 예측으로 계속 추종하는 시간 [s]
        self.predict_grace = self.declare_parameter('predict_grace', 0.25).value
        # 거리 소프트 밴드 [m] (원본 ±1cm 판정과 같은 크기)
        self.distance_band = self.declare_parameter('distance_band', 0.010).value

        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('Invalid command_angle_mode')

        for name in (
            'target_distance', 'kp', 'distance_kp',
            'max_velocity', 'max_acceleration', 'deadband_px',
            'max_jerk', 'camera_latency', 'predict_grace', 'distance_band',
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')

        # ---------- 내부 상수 ----------
        self.lead_limit = 0.10        # 목표각 - 실측각 최대 차 [rad] (원본 동일)
        self.velocity_tau = 0.06      # 속도 추종 시정수 [s] (가속도 명령 생성)
        # 이방성 필터 [각도, 거리]: 거리 쪽은 J 의 거리행(≈ L1·sin(bend))이 작아
        # 측정 노이즈가 관절속도로 크게 증폭되므로 더 강하게 필터링
        self.filter_alpha = np.array([0.5, 0.2])     # 측정 위치 반영률
        self.filter_beta = np.array([0.06, 0.015])   # 측정 속도 반영률
        self.ff_tau = 0.12            # 피드포워드 저역통과 [s]
        self.jump_threshold = np.array([math.radians(2.5), 0.02])   # [rad, m] 순간이동 판정
        self.max_feature_rate = np.array([1.5, 0.5])                # [rad/s, m/s]

        self.camera = None
        self.marker = None
        self.marker_time = None
        self.marker_seq = 0
        self.processed_seq = 0
        self.state_time = None

        self.q = None         # 센서 기준 현재 관절각 [아래축, 윗축] (연속)
        self.last_raw = None
        self.q_hist = deque(maxlen=100)       # (시각, q) 1 s
        self.last_tick = time.monotonic()

        # 진단
        self.marker_dt = None
        self.state_dt = None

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
            f'center_align (smooth) started | target={self.target_distance:.2f} m | '
            f'enabled={self.enabled} | clockwise decreases q1 and q2'
        )

    # ==================================================================
    # 상태 초기화
    # ==================================================================
    def reset_tracking(self):
        """로봇 피드백이 끊겼을 때만 사용 (원본처럼 모든 운동상태 초기화)."""
        self.target = None
        self.velocity = np.zeros(2)
        self.acceleration = np.zeros(2)
        self.v_ff = np.zeros(2)
        self.centered = False
        self.at_distance = False
        self.reset_estimate()

    def reset_estimate(self):
        """마커 추정 상태 초기화 (운동 명령은 건드리지 않음 → 끊김 없음)."""
        self.feature = None              # 현재 시각 추정 [각도 rad, 거리 m]
        self.feature_rate = np.zeros(2)  # 마커 자체 움직임에 의한 변화율
        self.feature_hist = deque(maxlen=60)   # (시각, feature) 0.6 s
        self.last_measure_time = None
        self.last_estimate_q = None
        self.jacobian = None

    # ==================================================================
    # 콜백
    # ==================================================================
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
        marker = (msg.position.x, msg.position.y, msg.position.z)
        # A. 무효 프레임 하나로 추종 상태를 초기화하지 않음 (예측으로 이어감)
        if not all(math.isfinite(v) for v in marker) or marker[2] <= 0:
            return

        now = time.monotonic()
        if self.marker_time is not None:
            dt = now - self.marker_time
            self.marker_dt = dt if self.marker_dt is None else 0.9 * self.marker_dt + 0.1 * dt

        self.marker = marker
        self.marker_time = now
        self.marker_seq += 1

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
        else:
            dt = now - self.state_time
            self.state_dt = dt if self.state_dt is None else 0.9 * self.state_dt + 0.1 * dt

        self.last_raw = raw
        self.state_time = now
        self.q_hist.append((now, self.q.copy()))

    # ==================================================================
    # 유틸
    # ==================================================================
    def command_angle(self, angle):
        if self.angle_mode == 'unsigned':
            return angle % math.tau
        if self.angle_mode == 'signed':
            return (angle + math.pi) % math.tau - math.pi
        return angle

    @staticmethod
    def interpolate(history, t):
        if not history:
            return None
        if t <= history[0][0]:
            return history[0][1]
        for i in range(len(history) - 1, 0, -1):
            t0, v0 = history[i - 1]
            t1, v1 = history[i]
            if t0 <= t <= t1:
                a = (t - t0) / max(t1 - t0, 1e-9)
                return (1.0 - a) * v0 + a * v1
        return history[-1][1]

    def measure_feature(self):
        """마커 측정 → [중앙 각도 오차(rad), 3차원 거리(m)]. (원본 tracking_error 와 같은 정의)"""
        x, _, z = self.marker
        if self.camera is None:
            angle = math.atan2(x, z)
        else:
            fx, cx, tx, center_x = self.camera
            image_x = cx + (fx * x + tx) / z
            angle = math.atan2(image_x - cx, fx) - math.atan2(center_x - cx, fx)
        if not math.isfinite(angle):
            return None
        return np.array([angle, math.hypot(*self.marker)])

    def angle_to_pixel(self, angle):
        if self.camera is None:
            return None
        fx, cx, _, center_x = self.camera
        a0 = math.atan2(center_x - cx, fx)
        return cx + fx * math.tan(angle + a0) - center_x

    # ==================================================================
    # C + D. 자기운동 보상 예측 + alpha-beta 추정
    # ==================================================================
    def propagate_estimate(self, now, dt):
        """매 제어주기: 로봇이 움직인 만큼(J·Δq) + 마커 자체 변화율만큼 추정값을 전진."""
        if self.feature is None:
            return
        dq = self.q - self.last_estimate_q
        self.feature = self.feature + self.jacobian @ dq + self.feature_rate * dt
        self.last_estimate_q = self.q.copy()
        self.feature_hist.append((now, self.feature.copy()))

    def correct_estimate(self, now):
        """새 마커 프레임: 촬영 시각의 추정값과 비교해 보정."""
        measured = self.measure_feature()
        if measured is None:
            return

        shift = self.camera[2] / self.camera[0] if self.camera else 0.0
        self.jacobian = observation_jacobian(self.q[1], self.marker, shift)

        t_capture = self.marker_time - self.camera_latency
        if self.feature is None:
            # 첫 측정: 촬영 이후 로봇이 움직인 만큼 보정해 현재 값으로 초기화
            q_cap = self.interpolate(self.q_hist, t_capture)
            q_cap = self.q if q_cap is None else q_cap
            self.feature = measured + self.jacobian @ (self.q - q_cap)
            self.feature_rate[:] = 0.0
            self.last_estimate_q = self.q.copy()
            self.last_measure_time = t_capture
            self.feature_hist.clear()
            self.feature_hist.append((now, self.feature.copy()))
            return

        predicted_at_capture = self.interpolate(self.feature_hist, t_capture)
        if predicted_at_capture is None:
            predicted_at_capture = self.feature
        residual = measured - predicted_at_capture

        if np.any(np.abs(residual) > self.jump_threshold):
            # 순간이동(가림 후 재검출, 손으로 옮김): 위치는 크게 반영하고,
            # 이전 운동상태는 더 이상 유효하지 않으므로 마커 속도 추정은 0 에서 다시 학습
            self.feature = self.feature + 0.8 * residual
            self.feature_rate[:] = 0.0
        else:
            self.feature = self.feature + self.filter_alpha * residual
            dt_meas = max(t_capture - self.last_measure_time, 1e-3)
            rate = self.feature_rate + (self.filter_beta / dt_meas) * residual
            self.feature_rate = np.clip(rate, -self.max_feature_rate, self.max_feature_rate)

        self.last_measure_time = t_capture
        self.feature_hist.append((now, self.feature.copy()))

    # ==================================================================
    # A + E. 저크·가속도·속도 제한된 운동 생성 (목표각은 항상 연속)
    # ==================================================================
    def move(self, desired_velocity, dt):
        if self.target is None:
            self.target = self.q.copy()

        desired_velocity = scale_to_limit(desired_velocity, self.max_velocity)

        # 속도 오차 → 원하는 가속도 (가속도 제한)
        desired_accel = (desired_velocity - self.velocity) / self.velocity_tau
        desired_accel = scale_to_limit(desired_accel, self.max_acceleration)

        # 가속도 변화율 제한 (저크 제한, S-커브)
        accel_change = scale_to_limit(desired_accel - self.acceleration, self.max_jerk * dt)
        self.acceleration = self.acceleration + accel_change

        new_velocity = self.velocity + self.acceleration * dt
        # 목표속도를 넘어 지나치지 않도록 (부호 반전 방지)
        for i in range(2):
            lo = min(self.velocity[i], desired_velocity[i])
            hi = max(self.velocity[i], desired_velocity[i])
            if not lo <= new_velocity[i] <= hi:
                new_velocity[i] = min(max(new_velocity[i], lo), hi)
                self.acceleration[i] = 0.0
        self.velocity = new_velocity

        # 모터가 뒤처져도 목표각이 실제각보다 계속 앞서가지 않게 제한 (원본 유지)
        next_target = self.target + self.velocity * dt
        lead = np.clip(next_target - self.q, -self.lead_limit, self.lead_limit)
        clipped = np.abs((self.q + lead) - next_target) > 1e-9
        self.target = self.q + lead
        # 제한에 걸린 축은 속도·가속도를 0 으로 (와인드업 방지)
        self.velocity[clipped] = 0.0
        self.acceleration[clipped] = 0.0

    def tracking_velocity(self):
        """B + D. 소프트 데드밴드 피드백 + 피드포워드 → 센서 기준 목표 관절속도."""
        angle_error = self.feature[0]
        distance_error = self.feature[1] - self.target_distance

        if self.camera is not None:
            angle_band = self.deadband_px / self.camera[0]
        else:
            angle_band = math.radians(0.4)

        rates = np.array([
            -self.kp * soft_error(angle_error, angle_band),
            -self.distance_kp * soft_error(distance_error, self.distance_band),
        ])
        feedback = damped_solve(self.jacobian, rates)

        # 제동거리 제한: 남은 관절 이동량 Δq 에서 멈출 수 있는 속도 이하로 → 오버슈트 방지
        remaining = np.abs(damped_solve(self.jacobian, -np.array([angle_error, distance_error])))
        brake = np.sqrt(2.0 * 0.8 * self.max_acceleration * remaining)
        feedback = np.sign(feedback) * np.minimum(np.abs(feedback), brake)

        # 피드포워드: 마커 자체 움직임(feature_rate)을 상쇄
        ff_target = damped_solve(self.jacobian, -self.feature_rate)
        a = self.period / (self.ff_tau + self.period)
        self.v_ff = self.v_ff + a * (ff_target - self.v_ff)

        # 상태 판정 (로그용; 제어는 연속)
        scale_a = 1.5 if self.centered else 1.0
        scale_d = 1.5 if self.at_distance else 1.0
        self.centered = abs(angle_error) <= angle_band * scale_a
        self.at_distance = abs(distance_error) <= self.distance_band * scale_d

        return feedback + self.v_ff, angle_error, distance_error

    # ==================================================================
    # 제어 루프 100 Hz
    # ==================================================================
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

        # C. 매 주기 예측
        self.propagate_estimate(now, dt)

        # D. 새 프레임이면 보정 (프레임당 한 번만)
        if self.marker is not None and self.marker_seq != self.processed_seq:
            self.processed_seq = self.marker_seq
            self.correct_estimate(now)

        marker_age = None if self.marker_time is None else now - self.marker_time
        detail = ''

        if self.feature is None or marker_age is None or marker_age >= self.timeout:
            # A. 오래 끊김: 추정 폐기, 부드럽게 감속 정지 (목표각 유지·연속)
            if self.feature is not None:
                self.reset_estimate()
            self.v_ff[:] = 0.0
            self.centered = self.at_distance = False
            self.move(np.zeros(2), dt)
            status = 'marker_lost'
        elif marker_age > self.predict_grace + self.camera_latency:
            # 짧은 끊김을 넘어섬: 마지막 추정 위치에서 감속 정지
            self.feature_rate[:] = 0.0
            self.v_ff[:] = 0.0
            self.move(np.zeros(2), dt)
            status = 'marker_waiting'
        else:
            velocity, angle_error, distance_error = self.tracking_velocity()
            self.move(velocity, dt)
            pixel = self.angle_to_pixel(angle_error)
            error_text = (f'{pixel:+.1f} px' if pixel is not None
                          else f'{math.degrees(angle_error):+.2f} deg')
            detail = (f' | error={error_text} | distance={self.feature[1]:.3f} m'
                      f' | marker_rate=({math.degrees(self.feature_rate[0]):+.1f} deg/s,'
                      f' {self.feature_rate[1]*100:+.1f} cm/s)')
            if self.centered and self.at_distance:
                status = 'aligned'
            else:
                status = 'tracking_pixel' if self.camera else 'tracking_pose'

        q1_des = self.command_angle(self.target[0])
        q2_des = self.command_angle(self.target[1])

        if self.enabled:
            msg = CMD()
            msg.q1des = float(q1_des)
            msg.q2des = float(q2_des)
            self.publisher.publish(msg)

        # F. 진단 정보
        lead = np.degrees(self.target - self.q)
        marker_hz = 1.0 / self.marker_dt if self.marker_dt else 0.0
        state_hz = 1.0 / self.state_dt if self.state_dt else 0.0
        self.get_logger().info(
            f'{status}{detail} | '
            f'q1des={q1_des:.3f} rad | q2des={q2_des:.3f} rad | '
            f'v=({self.velocity[0]:+.3f},{self.velocity[1]:+.3f}) rad/s | '
            f'lead=({lead[0]:+.2f},{lead[1]:+.2f}) deg | '
            f'marker {marker_hz:.0f} Hz, state {state_hz:.0f} Hz',
            throttle_duration_sec=0.5,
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
