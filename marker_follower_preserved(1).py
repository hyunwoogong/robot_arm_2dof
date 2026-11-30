import time
import math
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose
from twolink_msgs.msg import CMD, XYpos
from std_srvs.srv import Trigger


class MarkerFollower(Node):
    def __init__(self):
        super().__init__('marker_follower')
        for name, default in {
            'enabled': False, 'calibration_mode': True,
            'target_z': 0.4, 'kp_center': 2.0, 'kp_depth': 0.5,
            'mode': 'follow', 'direction': -1, 'deadband_px': 2.0,
            'command_angle_mode': 'continuous', 'max_velocity': 0.4,
            'max_acceleration': 2.0, 'test_range': 0.5,
            'camera_info_topic': '/camera/camera/color/camera_info',
        }.items():
            self.declare_parameter(name, default)
        self.dt = 0.01
        self.damping = 0.05
        self.max_velocity = self.get_parameter("max_velocity").value
        self.max_acceleration = self.get_parameter("max_acceleration").value
        self.test_range = self.get_parameter("test_range").value
        if not all(math.isfinite(v) and v > 0 for v in (self.max_velocity, self.max_acceleration, self.test_range)):
            raise ValueError("Motion limits must be positive")
        self.raw_q = None
        self.projection = None
        self.centered = False
        self.last_mode = None
        self.center_anchor = None
        self.max_tracking_error = 0.04
        self.deadband_x = 0.005
        self.deadband_z = 0.01
        self.alpha = 0.4
        self.timeout = 0.5
        self.depth_grace = 0.1
        self.max_sensor_skew = 0.15
        self.depth_roi = 3
        self.min_delta_q = 0.02
        self.max_calibration_rmse = 0.005
        self.samples = []
        self.J = self.J_inv = None
        self.q_cal = None
        self.bridge = CvBridge()
        self.marker = self.depth_image = self.depth_encoding = None
        self.camera_matrix = self.distortion = self.camera_size = None
        self.filtered_position = None
        self.q = self.q_start = self.q_des = None
        self.velocity = np.zeros(2)
        self.last_marker = self.last_depth = self.last_state = 0.0
        self.last_valid_depth = 0.0
        self.last_sample = None
        self.last_control = time.monotonic()
        self.active = False
        self.hold = None
        self.feedback_lost = False
        self.create_subscription(Pose, '/aruco/poses', self.marker_callback, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw', self.depth_callback, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.get_parameter('camera_info_topic').value, self.camera_info_callback, qos_profile_sensor_data)
        self.create_subscription(XYpos, '/robot_state', self.robot_callback, qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(CMD, '/des_value', 10)
        self.create_service(Trigger, '/capture_jacobian', self.capture_jacobian)
        self.create_service(Trigger, '/estimate_jacobian', self.estimate_jacobian)
        self.create_service(Trigger, '/reset_jacobian', self.reset_jacobian)
        self.create_timer(self.dt, self.control_loop)
        self.get_logger().info('MarkerFollower: manual Jacobian calibration; output disabled by default')

    def marker_callback(self, msg):
        p = np.array([msg.position.x, msg.position.y, msg.position.z])
        self.marker = p if np.isfinite(p).all() and p[2] > 0 else None
        if self.marker is not None:
            self.last_marker = time.monotonic()

    def depth_callback(self, msg):
        try:
            if msg.encoding not in ('16UC1', '32FC1'):
                self.depth_image = None
                return
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            self.depth_encoding = msg.encoding
            self.last_depth = time.monotonic()
        except Exception as e:
            self.depth_image = None
            self.get_logger().error(f'Depth Error: {e}', throttle_duration_sec=1.0)

    def camera_info_callback(self, msg):
        k = np.array(msg.k, dtype=float).reshape(3, 3)
        if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            return
        if msg.distortion_model not in ('plumb_bob', 'rational_polynomial', ''):
            return
        self.camera_matrix = k
        self.distortion = np.array(msg.d, dtype=float)
        self.camera_size = (msg.width, msg.height)
        fx, cx, tx = msg.p[0], msg.p[2], msg.p[3]
        self.projection = (fx, cx, tx, (msg.width-1)/2) if fx > 0 and msg.width > 0 and np.isfinite([fx,cx,tx]).all() else None

    def robot_callback(self, msg):
        q = np.array([msg.qpos1, msg.qpos2])
        if np.isfinite(q).all():
            if self.raw_q is None:
                self.q = q.copy()
            else:
                self.q += (q-self.raw_q+np.pi) % (2*np.pi)-np.pi
            self.raw_q = q.copy()
            q = self.q
            self.last_state = time.monotonic()
            if self.q_start is None:
                self.q_start = q.copy()
                self.q_des = q.copy()

    def get_marker_depth(self):
        if self.marker is None or self.depth_image is None or self.camera_matrix is None:
            return None
        x, y, z = self.marker
        points, _ = cv2.projectPoints(np.array([[x, y, z]], dtype=np.float64), np.zeros(3), np.zeros(3), self.camera_matrix, self.distortion)
        uv = points.reshape(2)
        if not np.isfinite(uv).all():
            return None
        u, v = np.rint(uv).astype(int)
        h, w = self.depth_image.shape[:2]
        if self.camera_size != (w, h) or not (0 <= u < w and 0 <= v < h):
            return None
        r = self.depth_roi
        roi = self.depth_image[max(0,v-r):min(h,v+r+1), max(0,u-r):min(w,u+r+1)].astype(float)
        if self.depth_encoding == '16UC1':
            roi *= 0.001
        valid = roi[np.isfinite(roi) & (roi > 0.15) & (roi < 3.0)]
        if valid.size < 5:
            return None
        depth = float(np.median(valid))
        return np.array([x / z * depth, depth])

    def sensors_fresh(self, now):
        return (self.q is not None and self.marker is not None and self.depth_image is not None
                and now-self.last_state <= self.timeout and now-self.last_marker <= self.timeout
                and now-self.last_depth <= self.timeout
                and abs(self.last_marker-self.last_depth) <= self.max_sensor_skew)

    def calibration_allowed(self):
        return self.get_parameter('calibration_mode').value and not self.get_parameter('enabled').value

    def capture_jacobian(self, request, response):
        now = time.monotonic()
        if not self.calibration_allowed():
            response.message = 'Require enabled=false and calibration_mode=true'
        elif not self.sensors_fresh(now):
            response.message = 'Invalid robot or marker data'
        else:
            p = self.get_marker_depth()
            if p is None or now-self.last_depth > self.depth_grace:
                response.message = 'Invalid or stale depth'
            else:
                self.samples.append((self.q.copy(), p.copy()))
                self.J = self.J_inv = None
                response.success = True
                response.message = f'Sample {len(self.samples)} | Q={self.q.tolist()} | XZ={p.tolist()}'
        return response

    def estimate_jacobian(self, request, response):
        if not self.calibration_allowed() or len(self.samples) < 5:
            response.message = 'Require disabled calibration mode and at least 5 samples'
            return response
        Q, P = map(np.array, zip(*self.samples))
        dQ, dP = Q-Q.mean(axis=0), P-P.mean(axis=0)
        if np.any(np.ptp(Q, axis=0) < self.min_delta_q) or np.linalg.matrix_rank(dQ) < 2 or np.linalg.cond(dQ) > 50:
            response.message = 'Insufficient independent joint movements'
            return response
        J = np.linalg.lstsq(dQ, dP, rcond=None)[0].T
        rmse = float(np.sqrt(np.mean((dP-dQ@J.T)**2)))
        if not np.isfinite(J).all() or np.linalg.matrix_rank(J) < 2 or np.linalg.cond(J) > 100 or rmse > self.max_calibration_rmse:
            response.message = f'Calibration rejected: J={J.tolist()}, RMSE={rmse:.6f} m'
            return response
        self.J = J
        self.J_inv = np.linalg.solve(J.T@J + self.damping**2*np.eye(2), J.T)
        self.q_cal = Q.mean(axis=0)
        self.q_start = self.q_cal.copy()
        self.q_des = self.q.copy()
        self.velocity[:] = 0
        response.success = True
        response.message = f'J={J.tolist()} | RMSE={rmse:.6f} m | condition={np.linalg.cond(J):.2f}'
        self.get_logger().info(response.message)
        return response

    def reset_jacobian(self, request, response):
        if not self.calibration_allowed():
            response.message = 'Disable tracking and enter calibration mode first'
            return response
        self.samples.clear()
        self.J = self.J_inv = self.q_cal = None
        self.velocity[:] = 0
        response.success = True
        response.message = 'Jacobian reset'
        return response

    @staticmethod
    def limit_vector(v, limit):
        peak = np.max(np.abs(v))
        return v * (limit/peak) if peak > limit else v

    def hold_position(self):
        self.velocity[:] = 0
        self.filtered_position = None
        self.last_sample = None
        self.last_valid_depth = 0.0
        if self.q is not None:
            if self.hold is None:
                self.hold = self.q.copy()
            self.q_des = self.hold.copy()
            if self.active:
                self.publish_command(self.q_des)

    def center_error(self, x, z):
        # x,z must describe the same ray, in color optical coordinates.
        if self.projection is None:
            angle = math.atan2(x, z)
            return angle, x, abs(angle) <= math.radians(0.4)
        fx, cx, tx, middle = self.projection
        pixel = cx + (fx*x+tx)/z - middle
        angle = math.atan2(pixel+middle-cx, fx)-math.atan2(middle-cx, fx)
        threshold = self.get_parameter('deadband_px').value * (1.5 if self.centered else 1.0)
        return angle, pixel*z/fx, abs(pixel) <= threshold

    def center_loop(self, now, dt):
        if self.center_anchor is None:
            self.center_anchor = self.q.copy()
        if self.marker is None or now-self.last_marker > self.timeout:
            self.centered = False
            self.hold_position()
            return
        if self.hold is not None:
            self.q_des = self.q.copy()
            self.hold = None
        x, _, z = self.marker
        angle, _, centered = self.center_error(x,z)
        self.centered = centered
        direction = self.get_parameter('direction').value
        kp = self.get_parameter('kp_center').value
        if direction not in (-1,1) or not math.isfinite(kp) or kp < 0:
            self.hold_position()
            return
        desired = np.array([0., 0. if centered else direction*kp*angle])
        self.apply_velocity(desired, dt, self.center_anchor, center_only=True)
        self.get_logger().info(f'CENTER | error={math.degrees(angle):+.2f}deg | Q={self.q.tolist()} Qdes={self.q_des.tolist()}', throttle_duration_sec=0.5)

    def apply_velocity(self, desired, dt, anchor, center_only=False):
        desired = self.limit_vector(desired, self.max_velocity)
        self.velocity += self.limit_vector(desired-self.velocity, self.max_acceleration*dt)
        next_q = self.q_des + self.velocity*dt
        if center_only:
            next_q[0] = anchor[0]
        lower = np.maximum(self.q-self.max_tracking_error, anchor-self.test_range)
        upper = np.minimum(self.q+self.max_tracking_error, anchor+self.test_range)
        if np.any(lower>upper):
            self.hold_position()
            self.get_logger().warn('Joint outside tracking range', throttle_duration_sec=1.0)
            return
        self.q_des = np.clip(next_q, lower, upper)
        saturated = np.abs(next_q-self.q_des)>1e-8
        self.velocity[saturated] = 0.0
        if np.any(saturated):
            self.get_logger().warn('Joint command limited', throttle_duration_sec=1.0)
        self.publish_command(self.q_des)

    def control_loop(self):
        now = time.monotonic()
        dt = np.clip(now-self.last_control, 0.001, 0.05)
        self.last_control = now
        enabled = self.get_parameter('enabled').value
        calibration = self.get_parameter('calibration_mode').value
        if not enabled or calibration:
            self.active = False
            self.center_anchor = None
            self.hold = None
            self.velocity[:] = 0
            if self.q is not None:
                self.q_des = self.q.copy()
        if self.q is None or now-self.last_state > self.timeout:
            self.velocity[:] = 0
            self.feedback_lost = True
            self.get_logger().warn('Robot feedback lost', throttle_duration_sec=1.0)
            return
        if self.feedback_lost:
            self.q_des = self.q.copy()
            self.hold = None
            self.filtered_position = None
            self.last_sample = None
            self.last_valid_depth = 0.0
            self.feedback_lost = False
            # Require explicit re-enable after feedback loss while tracking.
            if enabled:
                from rclpy.parameter import Parameter
                self.set_parameters([Parameter('enabled', value=False)])
                self.active = False
                return
        mode = self.get_parameter('mode').value
        if mode != self.last_mode:
            self.velocity[:] = 0
            self.q_des = self.q.copy()
            self.center_anchor = None
            self.centered = False
            self.hold = None
            self.last_mode = mode
        if mode not in ('center', 'follow'):
            self.hold_position()
            return
        if enabled and not calibration and mode == 'center':
            self.center_loop(now, dt)
            return
        if not self.sensors_fresh(now):
            self.hold_position()
            self.get_logger().warn('Marker or Depth data lost', throttle_duration_sec=1.0)
            return
        sample = (self.last_marker, self.last_depth)
        if sample != self.last_sample:
            p = self.get_marker_depth()
            self.last_sample = sample
            if p is not None:
                self.filtered_position = p.copy() if self.filtered_position is None else self.alpha*p+(1-self.alpha)*self.filtered_position
                self.last_valid_depth = min(self.last_marker, self.last_depth)
        if self.filtered_position is None or now-self.last_valid_depth > self.depth_grace:
            self.hold_position()
            self.get_logger().warn('Invalid marker Depth', throttle_duration_sec=1.0)
            return
        if self.hold is not None:
            self.q_des = self.q.copy()
            self.velocity[:] = 0
            self.hold = None
        x, z = self.filtered_position
        if calibration or not enabled or self.J_inv is None:
            self.get_logger().info(f'CALIBRATION | X={x:.4f} Z={z:.4f} Q={self.q.tolist()} samples={len(self.samples)}', throttle_duration_sec=0.5)
            return
        target = self.get_parameter('target_z').value
        kc = self.get_parameter('kp_center').value
        kd = self.get_parameter('kp_depth').value
        if not np.isfinite([target,kc,kd]).all() or target <= 0 or kc < 0 or kd < 0:
            self.hold_position()
            return
        _, ray_ex, centered = self.center_error(self.marker[0], self.marker[2])
        ex = ray_ex * z / self.marker[2]
        self.centered = centered
        ez = z-target
        ex = 0.0 if centered else ex
        ez = 0.0 if abs(ez)<self.deadband_z else ez
        # Measured J = derivative of relative marker position wrt reported joint angles.
        desired = -self.J_inv @ np.array([kc*ex, kd*ez])
        self.apply_velocity(desired, dt, self.q_cal)
        self.get_logger().info(f'X={x*100:+.2f}cm Depth={z*100:.2f}cm Ex={ex*100:+.2f}cm Ez={ez*100:+.2f}cm V={self.velocity.tolist()} Q={self.q.tolist()} Qdes={self.q_des.tolist()}', throttle_duration_sec=0.2)

    def publish_command(self, q_des):
        if (not self.get_parameter('enabled').value or self.get_parameter('calibration_mode').value
                or (self.get_parameter('mode').value != 'center' and self.J_inv is None) or not np.isfinite(q_des).all()):
            return
        if time.monotonic()-self.last_state > self.timeout:
            return
        cmd = CMD()
        cmd.xdes = cmd.ydes = 0.0
        mode = self.get_parameter('command_angle_mode').value
        if mode == 'unsigned':
            q_des = q_des % (2*np.pi)
        elif mode == 'signed':
            q_des = (q_des+np.pi) % (2*np.pi)-np.pi
        elif mode != 'continuous':
            return
        cmd.q1des, cmd.q2des = map(float, q_des)
        self.cmd_pub.publish(cmd)
        self.active = True



class CenterAlign(Node):
    def __init__(self):
        super().__init__('center_align')
        self.period = 0.01
        self.timeout = 0.5
        self.enabled = self.declare_parameter('enabled', True).value
        self.direction = self.declare_parameter('direction', -1).value
        self.kp = self.declare_parameter('kp', 2.0).value
        self.max_velocity = self.declare_parameter('max_velocity', 0.4).value
        self.max_acceleration = self.declare_parameter('max_acceleration', 2.0).value
        self.deadband_px = self.declare_parameter('deadband_px', 2.0).value
        self.angle_mode = self.declare_parameter('command_angle_mode', 'continuous').value
        camera_topic = self.declare_parameter('camera_info_topic', '/camera/camera_info').value
        if self.direction not in (-1, 1):
            raise ValueError('direction must be -1 or 1')
        if self.angle_mode not in ('continuous', 'unsigned', 'signed'):
            raise ValueError('command_angle_mode must be continuous, unsigned or signed')
        for name in ('kp', 'max_velocity', 'max_acceleration', 'deadband_px'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        self.camera = None
        self.marker = None
        self.marker_time = None
        self.state_time = None
        self.q1_start = None
        self.last_raw_q2 = None
        self.q2 = None
        self.q2_target = None
        self.velocity = 0.0
        self.centered = False
        self.last_tick = time.monotonic()
        marker_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Pose, '/aruco/poses', self.marker_cb, marker_qos)
        self.create_subscription(CameraInfo, camera_topic, self.camera_cb, qos_profile_sensor_data)
        self.create_subscription(XYpos, '/robot_state', self.robot_cb, qos_profile_sensor_data)
        self.publisher = self.create_publisher(CMD, '/des_value', 10)
        self.create_timer(self.period, self.control)
        self.get_logger().info(f'center_align started | enabled={self.enabled} | command_angle_mode={self.angle_mode}')

    def reset_tracking(self):
        self.q2_target = None
        self.velocity = 0.0
        self.centered = False

    def camera_cb(self, msg):
        fx, cx, tx = msg.p[0], msg.p[2], msg.p[3]
        if msg.width <= 0 or fx <= 0.0 or not all(math.isfinite(v) for v in (fx, cx, tx)):
            self.camera = None
            return
        center_x = (msg.width - 1) / 2.0
        self.camera = (fx, cx, tx, center_x)

    def marker_cb(self, msg):
        x, z = msg.position.x, msg.position.z
        if not (math.isfinite(x) and math.isfinite(z) and z > 0.0):
            self.marker = None
            self.reset_tracking()
            return
        now = time.monotonic()
        if self.marker_time is None or now - self.marker_time >= self.timeout:
            self.reset_tracking()
        self.marker = (x, z)
        self.marker_time = now

    def robot_cb(self, msg):
        q1, raw_q2 = msg.qpos1, msg.qpos2
        if not (math.isfinite(q1) and math.isfinite(raw_q2)):
            return
        now = time.monotonic()
        if self.last_raw_q2 is None:
            self.q1_start = q1
            self.q2 = raw_q2
            self.get_logger().info(f'시작 각도 | 아래축={math.degrees(q1):.2f}도 | 윗축={math.degrees(raw_q2):.2f}도')
        else:
            delta = math.remainder(raw_q2 - self.last_raw_q2, math.tau)
            self.q2 += delta
        if self.state_time is None or now - self.state_time >= self.timeout:
            self.reset_tracking()
        self.last_raw_q2 = raw_q2
        self.state_time = now

    def command_angle(self, angle):
        if self.angle_mode == 'unsigned':
            return angle % math.tau
        if self.angle_mode == 'signed':
            return (angle + math.pi) % math.tau - math.pi
        return angle

    def tracking_error(self):
        x, z = self.marker
        threshold_scale = 1.5 if self.centered else 1.0
        if self.camera is None:
            error = math.atan2(x, z)
            centered = abs(error) <= math.radians(0.4 * threshold_scale)
            return error, centered, 'pose', f'{math.degrees(error):+.2f} deg'
        fx, cx, tx, center_x = self.camera
        image_x = cx + (fx * x + tx) / z
        pixel_error = image_x - center_x
        if not math.isfinite(pixel_error):
            return None, False, 'pixel', 'invalid'
        error = math.atan2(image_x - cx, fx) - math.atan2(center_x - cx, fx)
        centered = abs(pixel_error) <= self.deadband_px * threshold_scale
        return error, centered, 'pixel', f'{pixel_error:+.1f} px'

    def control(self):
        now = time.monotonic()
        dt = min(now - self.last_tick, 2.0 * self.period)
        self.last_tick = now
        if self.state_time is None or now - self.state_time >= self.timeout:
            self.reset_tracking()
            self.get_logger().warn('Waiting for fresh /robot_state', throttle_duration_sec=1.0)
            return
        target = self.q2
        error_text = 'n/a'
        if self.marker is None or now - self.marker_time >= self.timeout:
            self.reset_tracking()
            status = 'marker_lost'
        else:
            error, centered, source, error_text = self.tracking_error()
            if error is None:
                self.reset_tracking()
                status = 'invalid_projection'
            elif centered:
                if not self.centered:
                    self.q2_target = self.q2
                self.centered = True
                self.velocity = 0.0
                target = self.q2_target
                status = f'centered_{source}'
            else:
                self.centered = False
                if self.q2_target is None:
                    self.q2_target = self.q2
                desired_velocity = self.direction * self.kp * error
                desired_velocity = max(-self.max_velocity, min(desired_velocity, self.max_velocity))
                max_change = self.max_acceleration * dt
                change = desired_velocity - self.velocity
                self.velocity += max(-max_change, min(change, max_change))
                self.q2_target += self.velocity * dt
                target = self.q2_target
                status = f'tracking_{source}'
        q2_des = self.command_angle(target)
        if self.enabled:
            msg = CMD()
            msg.q1des = float(self.q1_start)
            msg.q2des = float(q2_des)
            self.publisher.publish(msg)
        self.get_logger().info(f'{status} | error={error_text} | q2={math.degrees(self.q2):.2f} deg | q2des={math.degrees(q2_des):.2f} deg', throttle_duration_sec=0.5)


def main(args=None):
    import sys
    argv = list(sys.argv[1:] if args is None else args)
    # Select one controller only. Default is the calibrated two-joint follower.
    controller = MarkerFollower
    if '--center-only' in argv:
        argv.remove('--center-only')
        controller = CenterAlign
    rclpy.init(args=argv)
    node = None
    try:
        node = controller()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()
