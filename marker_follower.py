import time
from collections import deque

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose
from twolink_msgs.msg import CMD, XYpos


# ======================================================================
# 원래 marker_follower 기반 개선판 (토픽/파라미터/자코비안 동일, 추가 입력값 없음)
#
# 개선 요점
#  1) 자기운동 제거 필터
#     카메라에서 본 마커 좌표 s 는  s ≈ J·q + c(마커)  (J: 실측 자코비안)
#     → w = s - J·q 는 로봇이 움직여도 변하지 않고 '마커가 움직일 때만' 변한다.
#     기존 EMA 는 로봇 자신의 움직임까지 지연시켜 오버슈트/진동을 만들었지만,
#     w 를 필터링하면 그 위상지연이 사라진다. (촬영 시점 관절각으로 계산 → 영상 지연 보상)
#  2) 피드포워드: 필터가 추정한 마커 이동속도 ẇ 를 상쇄하는 관절속도를 미리 더함
#     → 움직이는 마커를 따라갈 때 생기는 추종 지연 감소
#  3) 부드러운 정지/재개: 마커 소실 시 즉시 0 이 아니라 가속도 제한으로 감속,
#     제동거리 제한으로 오버슈트 방지, 데드밴드 히스테리시스로 떨림 방지
# ======================================================================


class MarkerFollower(Node):

    def __init__(self):
        super().__init__('marker_follower')

        # ==========================================
        # 1. 제어 파라미터 (기존과 동일)
        # ==========================================

        self.enabled = self.declare_parameter('enabled', False).value

        # 목표 거리: 40cm
        self.target_z = self.declare_parameter('target_z', 0.4).value

        # 제어 주기: 50Hz
        self.dt = 0.02

        # 중앙 정렬 및 거리 제어 게인
        self.kp_center = self.declare_parameter('kp_center', 1.0).value
        self.kp_depth = self.declare_parameter('kp_depth', 0.5).value

        # Jacobian 감쇠 계수
        self.damping = 0.05

        # 최대 관절 속도 / 가속도
        self.max_velocity = 0.2
        self.max_acceleration = 0.8

        # 초기 자세 기준 관절 이동 범위
        self.test_range = 0.5

        # 실제 관절각과 목표 관절각 차이 제한
        self.max_tracking_error = 0.04

        # 중앙 정렬 허용 오차: 5mm / 거리 허용 오차: 1cm  (이탈은 2배: 히스테리시스)
        self.deadband_x = 0.005
        self.deadband_z = 0.01

        # 데이터 타임아웃 / Depth 오류 허용 / 센서 시간차
        self.timeout = 0.5
        self.depth_grace = 0.1
        self.max_sensor_skew = 0.15

        # Depth 측정 영역: 7x7
        self.depth_roi = 3

        # 관절별 회전 방향
        self.direction = np.array([
            self.declare_parameter('direction_q1', 1.0).value,
            self.declare_parameter('direction_q2', 1.0).value
        ])

        # ---------- 추가 내부 상수 (입력 불필요) ----------
        # 자기운동 제거 필터 (alpha-beta)
        self.alpha = 0.4             # 위치 보정 (기존 EMA 계수와 동일)
        self.beta = 0.05             # 속도 보정
        self.max_marker_speed = 0.3  # [m/s] 추정 마커 속도 상한
        self.gate = 0.08             # [m] 한 샘플 이상치 게이트
        self.jump = 0.015            # [m] 이보다 큰 잔차 = 순간 이동 → 위치만 갱신(속도 스파이크 방지)
        # 영상 촬영→수신 지연 가정 (/aruco/poses 에 시간정보 없음)
        self.camera_latency = 0.05
        # 구동 지연 보상 예측 시간
        self.lead_time = 0.04
        # 피드포워드 저역통과 시정수
        self.ff_tau = 0.15

        # ==========================================
        # 2. Jacobian (실측값 그대로)
        # ==========================================

        self.J = np.array([
            [0.85427, 0.81393],
            [0.00419, 0.22255]
        ])

        # Damped Least Squares
        self.J_inv = np.linalg.solve(
            self.J.T @ self.J + self.damping**2 * np.eye(2),
            self.J.T
        )

        # ==========================================
        # 3. 상태 변수
        # ==========================================

        self.bridge = CvBridge()

        self.marker = None
        self.depth_image = None
        self.depth_encoding = None

        self.camera_matrix = None
        self.distortion = None
        self.camera_size = None

        self.q = None
        self.q_start = None
        self.q_des = None
        self.q_hist = deque(maxlen=200)      # (시간, 모델 관절각)

        self.velocity = np.zeros(2)
        self.v_ff = np.zeros(2)

        # 자기운동 제거 필터 상태
        self.w = None            # 마커 고유 좌표 [x, z] - J·q
        self.w_vel = np.zeros(2)
        self.w_time = 0.0
        self.outliers = 0
        self.in_deadband = np.array([False, False])

        self.last_marker = 0.0
        self.last_depth = 0.0
        self.last_state = 0.0
        self.last_valid_depth = 0.0

        self.last_sample = None
        self.last_control = time.monotonic()

        self.active = False
        self.feedback_lost = False

        # ==========================================
        # 4. Subscriber (기존과 동일)
        # ==========================================

        self.marker_sub = self.create_subscription(
            Pose, '/aruco/poses', self.marker_callback, 10)

        self.depth_sub = self.create_subscription(
            Image, '/camera/camera/aligned_depth_to_color/image_raw',
            self.depth_callback, qos_profile_sensor_data)

        self.camera_info_sub = self.create_subscription(
            CameraInfo, '/camera/camera/color/camera_info',
            self.camera_info_callback, qos_profile_sensor_data)

        self.robot_sub = self.create_subscription(
            XYpos, '/robot_state', self.robot_callback, 10)

        # ==========================================
        # 5. Publisher
        # ==========================================

        self.cmd_pub = self.create_publisher(CMD, '/des_value', 10)

        # ==========================================
        # 6. 제어 타이머
        # ==========================================

        self.timer = self.create_timer(self.dt, self.control_loop)

        self.get_logger().info('Smooth Depth Marker Follower Started (ego-motion compensated)')
        self.get_logger().info(
            f'Enabled: {self.enabled} | Target Depth: {self.target_z:.2f} m')

    # ==============================================
    # 7. ArUco 마커 좌표 수신
    # ==============================================

    def marker_callback(self, msg):

        position = np.array([msg.position.x, msg.position.y, msg.position.z])

        if np.all(np.isfinite(position)) and position[2] > 0:
            self.marker = position
            self.last_marker = time.monotonic()
        else:
            self.marker = None

    # ==============================================
    # 8. 실제 Depth 영상 수신
    # ==============================================

    def depth_callback(self, msg):

        try:
            if msg.encoding not in ('16UC1', '32FC1'):
                self.depth_image = None
                return

            self.depth_image = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='passthrough')
            self.depth_encoding = msg.encoding
            self.last_depth = time.monotonic()

        except Exception as e:
            self.depth_image = None
            self.get_logger().error(f'Depth Error: {e}', throttle_duration_sec=1.0)

    # ==============================================
    # 9. 카메라 내부 파라미터
    # ==============================================

    def camera_info_callback(self, msg):

        matrix = np.array(msg.k, dtype=float).reshape(3, 3)

        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            return

        if msg.distortion_model not in ('plumb_bob', 'rational_polynomial', ''):
            return

        self.camera_matrix = matrix
        self.distortion = np.array(msg.d, dtype=float)
        self.camera_size = (msg.width, msg.height)

    # ==============================================
    # 10. 로봇 관절각 수신
    # ==============================================

    def robot_callback(self, msg):

        q = np.array([msg.qpos1, msg.qpos2])

        if not np.all(np.isfinite(q)):
            return

        self.q = q
        self.last_state = time.monotonic()

        # 자코비안 좌표(방향 보정된 관절각) 이력 → 촬영 시점 관절각 보간용
        self.q_hist.append((self.last_state, self.direction * q))

        if self.q_start is None:
            self.q_start = q.copy()
            self.q_des = q.copy()
            self.get_logger().info(
                f'Initial Q1: {np.rad2deg(q[0]):.2f} deg | '
                f'Initial Q2: {np.rad2deg(q[1]):.2f} deg')

    def q_model_at(self, t):
        """시각 t 의 (방향 보정된) 관절각 - 선형보간."""
        h = self.q_hist
        if not h:
            return None
        if t <= h[0][0]:
            return h[0][1]
        for i in range(len(h) - 1, 0, -1):
            t0, q0 = h[i - 1]
            t1, q1 = h[i]
            if t0 <= t <= t1:
                a = (t - t0) / max(t1 - t0, 1e-9)
                return (1.0 - a) * q0 + a * q1
        return h[-1][1]

    # ==============================================
    # 11. 마커 위치에서 실제 Depth 측정 (기존과 동일)
    # ==============================================

    def get_marker_depth(self):

        if (self.marker is None or self.depth_image is None
                or self.camera_matrix is None):
            return None

        x, y, z = self.marker

        if z <= 0:
            return None

        points, _ = cv2.projectPoints(
            np.array([[x, y, z]], dtype=np.float64),
            np.zeros(3), np.zeros(3),
            self.camera_matrix, self.distortion)

        u_float, v_float = points.reshape(2)

        if not np.all(np.isfinite([u_float, v_float])):
            return None

        u = int(round(u_float))
        v = int(round(v_float))

        height, width = self.depth_image.shape[:2]

        if self.camera_size != (width, height):
            return None

        if not (0 <= u < width and 0 <= v < height):
            return None

        r = self.depth_roi
        roi = self.depth_image[
            max(0, v - r):min(height, v + r + 1),
            max(0, u - r):min(width, u + r + 1)
        ].astype(np.float64)

        if self.depth_encoding == '16UC1':
            roi *= 0.001

        valid = roi[np.isfinite(roi) & (roi > 0.15) & (roi < 3.0)]

        if valid.size < 5:
            return None

        depth_z = float(np.median(valid))
        depth_x = (x / z) * depth_z

        return np.array([depth_x, depth_z])

    # ==============================================
    # 12. 자기운동 제거 필터  (기존 EMA 대체)
    # ==============================================

    def reset_filter(self):
        self.w = None
        self.w_vel[:] = 0.0
        self.outliers = 0

    def update_filter(self, position, t_capture):

        q_cap = self.q_model_at(t_capture)
        if q_cap is None:
            return False

        # 로봇 움직임 성분을 뺀 '마커 고유 좌표'
        w_meas = position - self.J @ q_cap

        if self.w is None:
            self.w = w_meas
            self.w_vel[:] = 0.0
            self.w_time = t_capture
            return True

        dt = t_capture - self.w_time
        if dt <= 1e-4:
            return False

        w_pred = self.w + self.w_vel * dt
        r = w_meas - w_pred

        # 이상치 게이트 (연속 3회면 실제 이동으로 보고 재초기화)
        if np.linalg.norm(r) > self.gate:
            self.outliers += 1
            if self.outliers >= 3:
                self.w = w_meas
                self.w_vel[:] = 0.0
                self.w_time = t_capture
                self.outliers = 0
            return False

        self.outliers = 0
        if np.linalg.norm(r) > self.jump:
            # 계단형 이동: 속도 추정에 반영하면 피드포워드가 과도해져 오버슈트 → 위치만 반영
            self.w = w_pred + 0.7 * r
        else:
            self.w = w_pred + self.alpha * r
            self.w_vel = self.limit_vector(
                self.w_vel + (self.beta / dt) * r, self.max_marker_speed)
        self.w_time = t_capture
        return True

    def estimated_position(self, now, q_model_now):
        """현재(+구동지연) 시점의 카메라 좌표 마커 위치 [x, z] 추정."""
        h = min(max(now - self.w_time, 0.0) + self.lead_time, 0.25)
        return self.w + self.w_vel * h + self.J @ q_model_now

    # ==============================================
    # 13. 벡터 크기 제한 (방향 유지)
    # ==============================================

    def limit_vector(self, vector, limit):

        peak = np.max(np.abs(vector))

        if peak > limit:
            vector = vector * (limit / peak)

        return vector

    # ==============================================
    # 14. 목표 관절각 적분 + 안전 범위 (공통)
    # ==============================================

    def integrate_and_publish(self, desired_velocity, dt):
        """desired_velocity: 실제 로봇 관절 좌표계의 목표 속도."""

        # 가속도 제한
        dv = self.limit_vector(desired_velocity - self.velocity,
                               self.max_acceleration * dt)
        self.velocity += dv

        if self.q_des is None:
            self.q_des = self.q.copy()

        next_q = self.q_des + self.velocity * dt

        lower = np.maximum(self.q - self.max_tracking_error,
                           self.q_start - self.test_range)
        upper = np.minimum(self.q + self.max_tracking_error,
                           self.q_start + self.test_range)

        if np.any(lower > upper):
            self.velocity[:] = 0.0
            self.q_des = self.q.copy()
            self.get_logger().warn('Joint outside tracking range!',
                                   throttle_duration_sec=1.0)
            self.publish_command(self.q_des)
            return

        self.q_des = np.clip(next_q, lower, upper)

        # 제한에 걸린 축 속도 0 (안티와인드업)
        saturated = np.abs(next_q - self.q_des) > 1e-8
        self.velocity[saturated] = 0.0
        if np.any(saturated):
            self.get_logger().warn('Joint command limited', throttle_duration_sec=1.0)

        self.publish_command(self.q_des)

    # ==============================================
    # 15. 메인 제어 루프
    # ==============================================

    def control_loop(self):

        now = time.monotonic()
        dt = np.clip(now - self.last_control, 0.001, 0.05)
        self.last_control = now

        # ------------------------------------------
        # 로봇 데이터 확인
        # ------------------------------------------

        if self.q is None:
            return

        if now - self.last_state > self.timeout:
            self.velocity[:] = 0.0
            self.v_ff[:] = 0.0
            self.feedback_lost = True
            self.get_logger().error('Robot feedback lost!', throttle_duration_sec=1.0)
            return

        if self.feedback_lost:
            self.q_des = self.q.copy()
            self.velocity[:] = 0.0
            self.reset_filter()
            self.last_sample = None
            self.feedback_lost = False

        # 비활성(dry-run) 상태: 명령은 현재각을 따라감 → 활성화 순간 무충격
        if not self.active:
            self.q_des = self.q.copy()
            self.velocity[:] = 0.0

        # ------------------------------------------
        # 마커 및 Depth 데이터 확인
        # ------------------------------------------

        marker_ok = not (
            self.marker is None
            or now - self.last_marker > self.timeout
            or now - self.last_depth > self.timeout
            or abs(self.last_marker - self.last_depth) > self.max_sensor_skew
        )

        if marker_ok:
            sample = (self.last_marker, self.last_depth)
            if sample != self.last_sample:
                self.last_sample = sample
                position = self.get_marker_depth()
                if position is not None:
                    # 촬영 시각 = 수신 시각 - 카메라 지연
                    if self.update_filter(position, self.last_marker - self.camera_latency):
                        self.last_valid_depth = now

        tracking = (
            marker_ok
            and self.w is not None
            and now - self.last_valid_depth <= self.depth_grace + self.camera_latency
        )

        # ------------------------------------------
        # 마커 없음 → 가속도 제한으로 부드럽게 정지 후 유지
        # ------------------------------------------

        if not tracking:
            if self.w is not None and now - self.w_time > self.timeout:
                self.reset_filter()          # 오래된 추정은 버림
            self.in_deadband = np.array([False, False])
            self.v_ff[:] = 0.0
            self.get_logger().warn('Marker or Depth data lost! (smooth stop)',
                                   throttle_duration_sec=1.0)
            self.integrate_and_publish(np.zeros(2), dt)
            return

        # ------------------------------------------
        # 16. 오차 (자기운동 보상된 추정 위치 기준)
        # ------------------------------------------

        q_model = self.direction * self.q
        x, z = self.estimated_position(now, q_model)

        error_x = x
        error_z = z - self.target_z

        # 축별 히스테리시스 데드밴드: 진입은 기준값, 재추종은 1.5배를 넘을 때
        k = np.where(self.in_deadband, 1.5, 1.0)
        self.in_deadband = np.array([abs(error_x) < k[0] * self.deadband_x,
                                     abs(error_z) < k[1] * self.deadband_z])

        weighted_error = np.array([
            0.0 if self.in_deadband[0] else self.kp_center * error_x,
            0.0 if self.in_deadband[1] else self.kp_depth * error_z
        ])

        # ------------------------------------------
        # 17. Jacobian 기반 목표 관절 속도
        #     피드백:     -J⁺·K·e
        #     피드포워드: -J⁺·ẇ   (마커 이동 상쇄, 저역통과)
        # ------------------------------------------

        v_fb_model = -(self.J_inv @ weighted_error)

        # 제동거리 제한: 남은 관절 이동량 Δq 에 대해 |v| ≤ √(2·a·|Δq|) → 오버슈트 방지
        dq_remaining = np.abs(self.J_inv @ np.array([error_x, error_z]))
        v_brake = np.sqrt(2.0 * self.max_acceleration * 0.8 * dq_remaining)
        v_fb_model = np.sign(v_fb_model) * np.minimum(np.abs(v_fb_model), v_brake)

        ff_target = -(self.J_inv @ self.w_vel)
        a_ff = dt / (self.ff_tau + dt)
        self.v_ff += a_ff * (ff_target - self.v_ff)

        desired_velocity = (v_fb_model + self.v_ff) * self.direction

        # ------------------------------------------
        # 18. 속도 제한 → 19~21. 가속도 제한 / 적분 / 안전 범위 / 발행
        # ------------------------------------------

        desired_velocity = self.limit_vector(desired_velocity, self.max_velocity)
        self.integrate_and_publish(desired_velocity, dt)

        # ------------------------------------------
        # 23. 디버깅 로그
        # ------------------------------------------

        self.get_logger().info(
            f'X={x*100:+.2f}cm | '
            f'Depth={z*100:.2f}cm | '
            f'Target={self.target_z*100:.1f}cm | '
            f'Ex={error_x*100:+.2f}cm | '
            f'Ez={error_z*100:+.2f}cm | '
            f'{"HOLD" if self.in_deadband.all() else "TRACK"} | '
            f'Vm=({self.w_vel[0]*100:+.1f},{self.w_vel[1]*100:+.1f})cm/s | '
            f'V1={self.velocity[0]:+.3f} | '
            f'V2={self.velocity[1]:+.3f} | '
            f'Q1={np.rad2deg(self.q[0]):.2f}deg | '
            f'Q2={np.rad2deg(self.q[1]):.2f}deg | '
            f'Q1des={np.rad2deg(self.q_des[0]):.2f}deg | '
            f'Q2des={np.rad2deg(self.q_des[1]):.2f}deg',
            throttle_duration_sec=0.2
        )

    # ==============================================
    # 24. 실제 로봇 명령 발행
    # ==============================================

    def publish_command(self, q_des):

        if not self.enabled:
            return

        if not np.all(np.isfinite(q_des)):
            return

        cmd = CMD()
        cmd.xdes = 0.0
        cmd.ydes = 0.0
        cmd.q1des = float(q_des[0])
        cmd.q2des = float(q_des[1])

        self.cmd_pub.publish(cmd)
        self.active = True


def main(args=None):

    rclpy.init(args=args)
    node = MarkerFollower()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
