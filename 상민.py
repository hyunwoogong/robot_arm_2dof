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

        self.camera = None
        self.marker = None
        self.marker_time = None
        self.state_time = None

        self.q = None

