"""ROS 2 node to visualize YOLO detections and control explore_lite."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import os
import shlex
import signal
import subprocess
import time
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CompressedImage, LaserScan
from std_msgs.msg import Bool
import torch
from ultralytics import YOLO

 


@dataclass
class BoundingBoxPixels:
    """Pixel-based bounding box helper."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    def center(self) -> Tuple[float, float]:
        return (
            (self.x_min + self.x_max) / 2.0,
            (self.y_min + self.y_max) / 2.0,
        )

    @classmethod
    def from_xyxy(
        cls, coords: np.ndarray, width: int, height: int
    ) -> Optional["BoundingBoxPixels"]:
        if coords is None or len(coords) != 4:
            return None

        x_min = int(max(0, min(width - 1, round(float(coords[0])))))
        y_min = int(max(0, min(height - 1, round(float(coords[1])))))
        x_max = int(max(0, min(width - 1, round(float(coords[2])))))
        y_max = int(max(0, min(height - 1, round(float(coords[3])))))

        if x_max <= x_min or y_max <= y_min:
            return None

        return cls(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


@dataclass
class DetectionResult:
    bbox: BoundingBoxPixels
    label: str
    confidence: float


@dataclass
class BoxWorldEstimate:
    position: Tuple[float, float]
    range_m: float
    timestamp: float
    associated_label: Optional[str] = None


class BoxMonitorNode(Node):
    """Subscribe to YOLO outputs, draw bounding boxes and stop explore_lite when needed."""

    def __init__(self) -> None:
        super().__init__("box_monitor")

        if not self.has_parameter("use_sim_time"):
            self.declare_parameter("use_sim_time", False)
        self.image_topic = self.declare_parameter(
            "image_topic", "/oakd/rgb/preview/image_raw/compressed"
        ).value
        self.resume_topic = self.declare_parameter(
            "resume_topic", "/explore/resume"
        ).value
        self.target_label = self.declare_parameter("target_label", "box").value
        self.model_path = self.declare_parameter("model_path", "yolov8m.pt").value
        requested_device = self.declare_parameter("device", "cuda:0").value
        self.device = self._select_device(requested_device)
        self.confidence_threshold = float(
            self.declare_parameter("confidence_threshold", 0.8).value
        )
        self.imgsz = int(self.declare_parameter("imgsz", 640).value)
        self.window_width = int(self.declare_parameter("window_width", 960).value)
        self.window_height = int(self.declare_parameter("window_height", 720).value)
        self.detection_frames_required = int(
            self.declare_parameter("consecutive_frames", 10).value
        )
        self.show_window = bool(self.declare_parameter("show_window", True).value)
        self.window_name = self.declare_parameter(
            "window_name", "YOLO Detections"
        ).value
        self.manage_stack = bool(self.declare_parameter("manage_stack", True).value)
        self.setup_script_path = self.declare_parameter("setup_script_path", "").value
        self.slam_launch_cmd = self.declare_parameter(
            "slam_launch_cmd", "ros2 launch turtlebot4_navigation slam.launch.py"
        ).value
        self.slam_wait_topic = self.declare_parameter("slam_wait_topic", "/map").value
        self.slam_wait_timeout = float(
            self.declare_parameter("slam_wait_timeout", 60.0).value
        )
        self.nav2_launch_cmd = self.declare_parameter(
            "nav2_launch_cmd", "ros2 launch turtlebot4_navigation nav2.launch.py"
        ).value
        self.nav2_wait_topic = self.declare_parameter(
            "nav2_wait_topic", "/navigate_to_pose/_action/status"
        ).value
        self.nav2_wait_timeout = float(
            self.declare_parameter("nav2_wait_timeout", 60.0).value
        )
        self.explore_launch_cmd = self.declare_parameter(
            "explore_launch_cmd", "ros2 launch explore_lite explore.launch.py"
        ).value
        self.explore_wait_topic = self.declare_parameter(
            "explore_wait_topic", self.resume_topic
        ).value
        self.explore_wait_timeout = float(
            self.declare_parameter("explore_wait_timeout", 60.0).value
        )
        self.launch_poll_period = float(
            self.declare_parameter("launch_poll_period", 0.5).value
        )
        self.box_fill_ratio_threshold = float(
            self.declare_parameter("box_fill_ratio_threshold", 0.4).value
        )
        self.box_duplicate_radius = float(
            self.declare_parameter("box_duplicate_radius_m", 1.0).value
        )
        self.approach_linear_speed = float(
            self.declare_parameter("approach_linear_speed", 0.2).value
        )
        self.approach_angular_gain = float(
            self.declare_parameter("approach_angular_gain", 1.5).value
        )
        self.approach_lost_timeout = float(
            self.declare_parameter("approach_lost_timeout", 3.0).value
        )
        self.approach_detection_frames = int(
            self.declare_parameter("approach_detection_frames", 5).value
        )
        self.estimate_wait_seconds = float(
            self.declare_parameter("estimate_wait_seconds", 5.0).value
        )
        self.cmd_vel_topic = self.declare_parameter("cmd_vel_topic", "/cmd_vel").value
        self.pose_topic = self.declare_parameter("pose_topic", "/slam_out_pose").value
        self.scan_topic = self.declare_parameter("scan_topic", "/scan").value
        self.odom_topic = self.declare_parameter("odometry_topic", "/odom").value
        self.sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
        self.launch_in_terminals = bool(
            self.declare_parameter("launch_in_terminals", True).value
        )
        self.launch_working_directory = self.declare_parameter(
            "launch_working_directory",
            "",
        ).value
        self.slam_working_directory = self.declare_parameter(
            "slam_working_directory",
            "",
        ).value
        self.nav2_working_directory = self.declare_parameter(
            "nav2_working_directory",
            "",
        ).value
        self.explore_working_directory = self.declare_parameter(
            "explore_working_directory",
            "",
        ).value
        self.slam_setup_script_path = self.declare_parameter(
            "slam_setup_script_path",
            "",
        ).value
        self.nav2_setup_script_path = self.declare_parameter(
            "nav2_setup_script_path",
            "",
        ).value
        self.explore_setup_script_path = self.declare_parameter(
            "explore_setup_script_path",
            "",
        ).value
        self.slam_pre_commands = self._parse_pre_commands("slam_pre_commands")
        self.nav2_pre_commands = self._parse_pre_commands("nav2_pre_commands")
        self.explore_pre_commands = self._parse_pre_commands("explore_pre_commands")
        self.associated_labels = self._parse_label_list(
            "associated_labels", default=["cup", "bottle"]
        )
        self.context_center_tolerance_px = float(
            self.declare_parameter("context_center_tolerance_px", 120.0).value
        )
        self.terminal_command_template = self.declare_parameter(
            "terminal_command_template",
            "gnome-terminal --title {name} -- bash -lc {command}",
        ).value

        self.explore_paused = False
        self.detected_box_positions: List[BoxWorldEstimate] = []
        self.found_associated_labels: Set[str] = set()
        self.max_detected_boxes = 2
        self.current_pose: Optional[PoseStamped] = None
        self.latest_scan: Optional[LaserScan] = None
        self.last_resume_command: Optional[bool] = None
        self.launched_processes: List[Tuple[str, subprocess.Popen]] = []
        self.model = self._load_model()

        self.cmd_vel_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.pose_sub = self.create_subscription(PoseStamped, self.pose_topic, self._on_pose, 10)
        self.odom_sub = None
        if self.odom_topic and self.odom_topic != self.pose_topic:
            self.odom_sub = self.create_subscription(
                Odometry,
                self.odom_topic,
                self._on_odom,
                10,
            )
        self.scan_sub = self.create_subscription(
            LaserScan,
            self.scan_topic,
            self._on_scan,
            self.sensor_qos,
        )

        self.image_sub = self.create_subscription(
            CompressedImage,
            self.image_topic,
            self._on_image,
            self.sensor_qos,
        )
        self.resume_pub = self.create_publisher(Bool, self.resume_topic, 10)
        self.resume_sub = self.create_subscription(
            Bool,
            self.resume_topic,
            self._on_resume_topic,
            10,
        )

        self.state: Optional["RobotState"] = None
        self._transition_to(ExploreState(self))

        if self.manage_stack:
            self._orchestrate_stack()

        if self.window_width <= 0 or self.window_height <= 0:
            self.get_logger().warning(
                f"Invalid window dimensions ({self.window_width} x {self.window_height}). "
                "Falling back to 960x720."
            )
            self.window_width, self.window_height = 960, 720

        if self.show_window:
            try:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, self.window_width, self.window_height)
            except cv2.error as exc:
                self.get_logger().warning(
                    f"Failed to create OpenCV window: {exc}. Set show_window:=False in headless environments."
                )
                self.show_window = False

        self.get_logger().info(
            f"box_monitor node started. Target label '{self.target_label}', "
            f"threshold={self.detection_frames_required} frames, model={self.model_path}",
        )

    def _load_model(self) -> YOLO:
        try:
            model = YOLO(self.model_path)
            self.get_logger().info(f"Loaded Ultralytics model: {self.model_path}")
            return model
        except Exception as exc:
            self.get_logger().fatal(
                f"Failed to load Ultralytics model '{self.model_path}': {exc}"
            )
            raise

    def _select_device(self, requested_device: str) -> str:
        if requested_device.lower().startswith("cuda") and not torch.cuda.is_available():
            self.get_logger().warning(
                f"Requested GPU device '{requested_device}' but CUDA is not available. Falling back to CPU."
            )
            return "cpu"
        return requested_device

    def _parse_pre_commands(self, param_name: str) -> List[str]:
        value = self.declare_parameter(param_name, "").value
        commands: List[str] = []
        if isinstance(value, str):
            for chunk in value.split("&&"):
                chunk = chunk.strip()
                if chunk:
                    commands.append(chunk)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str):
                    chunk = item.strip()
                    if chunk:
                        commands.append(chunk)
        return commands

    def _parse_label_list(self, param_name: str, default: Optional[List[str]] = None) -> List[str]:
        raw_value = self.declare_parameter(param_name, default or []).value
        labels: List[str] = []
        if isinstance(raw_value, str):
            for chunk in raw_value.replace(",", " ").split():
                cleaned = chunk.strip()
                if cleaned:
                    labels.append(cleaned)
        elif isinstance(raw_value, (list, tuple)):
            for item in raw_value:
                if isinstance(item, str):
                    cleaned = item.strip()
                    if cleaned:
                        labels.append(cleaned)
        else:
            labels.extend(default or [])
        return labels

    def _orchestrate_stack(self) -> None:
        steps = [
            {
                "name": "SLAM",
                "command": self.slam_launch_cmd,
                "wait_topic": self.slam_wait_topic,
                "timeout": self.slam_wait_timeout,
                "working_dir": self.slam_working_directory,
                "setup_script": self.slam_setup_script_path,
                "pre_commands": self.slam_pre_commands,
            },
            {
                "name": "Nav2",
                "command": self.nav2_launch_cmd,
                "wait_topic": self.nav2_wait_topic,
                "timeout": self.nav2_wait_timeout,
                "working_dir": self.nav2_working_directory,
                "setup_script": self.nav2_setup_script_path,
                "pre_commands": self.nav2_pre_commands,
            },
            {
                "name": "Explore Lite",
                "command": self.explore_launch_cmd,
                "wait_topic": self.explore_wait_topic,
                "timeout": self.explore_wait_timeout,
                "working_dir": self.explore_working_directory,
                "setup_script": self.explore_setup_script_path,
                "pre_commands": self.explore_pre_commands,
            },
        ]

        for step in steps:
            name = step["name"]
            command = step["command"]
            wait_topic = step["wait_topic"]
            timeout = step["timeout"]
            working_dir = step.get("working_dir")
            setup_script = step.get("setup_script")
            pre_commands = step.get("pre_commands")
            if not command:
                self.get_logger().info(f"Skipping {name} launch because command is empty")
                continue
            self.get_logger().info(f"Launching {name}: {command}")
            process = self._spawn_process(
                name,
                command,
                working_directory=working_dir,
                setup_script=setup_script,
                pre_commands=pre_commands,
            )
            if process is None:
                self.get_logger().error(f"Failed to launch {name}; continuing")
                continue
            if wait_topic:
                if self._wait_for_topic(wait_topic, timeout):
                    self.get_logger().info(f"Detected topic '{wait_topic}' for {name}")
                else:
                    self.get_logger().warning(
                        f"Timed out waiting for topic '{wait_topic}' after launching {name}"
                    )

        # ensure explore_lite starts moving once orchestration finishes
        self._publish_resume("orchestrated startup")

    def _prepare_launch_command(
        self,
        command: str,
        working_directory: Optional[str] = None,
        setup_script: Optional[str] = None,
        pre_commands: Optional[List[str]] = None,
    ) -> str:
        parts: List[str] = []
        target_dir = working_directory or self.launch_working_directory
        if target_dir:
            parts.append(f"cd {shlex.quote(target_dir)}")

        script_path = setup_script if setup_script is not None else self.setup_script_path
        if script_path:
            effective_path = script_path
            if not os.path.isabs(effective_path) and target_dir:
                effective_path = os.path.join(target_dir, effective_path)
            parts.append(f"source {shlex.quote(effective_path)}")

        if pre_commands:
            parts.extend(pre_commands)

        parts.append(command)
        return " && ".join(parts)

    def _build_launch_shell(self, base_command: str) -> str:
        return f"bash -lc {shlex.quote(base_command)}"

    def _build_terminal_command(self, name: str, base_command: str) -> str:
        title = shlex.quote(name)
        command_with_shell = shlex.quote(f"{base_command}; exec bash")
        template = self.terminal_command_template
        if "{name}" not in template or "{command}" not in template:
            self.get_logger().warning(
                "terminal_command_template must contain {name} and {command}; falling back to defaults"
            )
            template = "gnome-terminal --title {name} -- bash -lc {command}"
        return template.format(name=title, command=command_with_shell)

    def _spawn_process(
        self,
        name: str,
        command: str,
        working_directory: Optional[str] = None,
        setup_script: Optional[str] = None,
        pre_commands: Optional[List[str]] = None,
    ) -> Optional[subprocess.Popen]:
        env = os.environ.copy()
        base_command = self._prepare_launch_command(
            command,
            working_directory=working_directory,
            setup_script=setup_script,
            pre_commands=pre_commands,
        )
        self.get_logger().info(f"[{name}] Prepared launch command: {base_command}")
        if self.launch_in_terminals:
            full_command = self._build_terminal_command(name, base_command)
        else:
            full_command = self._build_launch_shell(base_command)
        try:
            process = subprocess.Popen(
                full_command,
                shell=True,
                env=env,
                preexec_fn=os.setsid,
            )
        except FileNotFoundError as exc:
            self.get_logger().error(
                f"Terminal command not found while launching {name}: {exc}"
            )
            return None
        except Exception as exc:
            self.get_logger().error(f"Failed to spawn {name} process: {exc}")
            return None

        self.launched_processes.append((name, process))
        return process

    def _wait_for_topic(self, topic_name: str, timeout: float) -> bool:
        if not topic_name:
            return True

        start = time.time()
        poll = max(0.1, self.launch_poll_period)
        while rclpy.ok():
            topics = {name for name, _ in self.get_topic_names_and_types()}
            if topic_name in topics:
                return True
            if timeout > 0 and (time.time() - start) > timeout:
                return False
            time.sleep(poll)
        return False

    def _on_image(self, msg: CompressedImage) -> None:
        frame = self._decode_image(msg)
        if frame is None:
            return

        detections = self._run_inference(frame)
        if detections:
            self._draw_detections(frame, detections)

        now = self.get_clock().now().nanoseconds / 1e9
        if self.state is not None:
            next_state = self.state.handle(frame, detections, now)
            if next_state is not None:
                self._transition_to(next_state)

        if self.show_window:
            frame_to_show = self._prepare_frame_for_display(frame)
            cv2.imshow(self.window_name, frame_to_show)
            cv2.waitKey(1)

    def _decode_image(self, msg: CompressedImage) -> Optional[np.ndarray]:
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            self.get_logger().warning("Failed to decode compressed image")
        return frame

    def _run_inference(self, frame: np.ndarray) -> List[DetectionResult]:
        try:
            results = self.model.predict(
                source=frame,
                conf=self.confidence_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
                stream=False,
            )
        except Exception as exc:
            self.get_logger().error(f"Ultralytics inference failed: {exc}")
            return []

        height, width = frame.shape[:2]
        detections: List[DetectionResult] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or boxes.xyxy is None:
                continue

            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy() if boxes.conf is not None else None
            class_ids = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else None
            if confs is None or class_ids is None:
                continue

            for coords, conf, cls_id in zip(xyxy, confs, class_ids):
                bbox = BoundingBoxPixels.from_xyxy(coords, width, height)
                if bbox is None:
                    continue
                label_lookup = getattr(result, "names", {}) or {}
                label = label_lookup.get(int(cls_id), str(int(cls_id)))
                detections.append(
                    DetectionResult(
                        bbox=bbox,
                        label=label,
                        confidence=float(conf),
                    )
                )

        return detections

    def _draw_detections(self, frame: np.ndarray, detections: List[DetectionResult]) -> None:
        for detection in detections:
            bbox_px = detection.bbox
            color = (0, 0, 255) if detection.label == self.target_label else (0, 255, 0)
            cv2.rectangle(
                frame,
                (bbox_px.x_min, bbox_px.y_min),
                (bbox_px.x_max, bbox_px.y_max),
                color,
                2,
            )

            label = detection.label
            score = detection.confidence
            text = f"{label} {score:.2f}"
            text_org = (bbox_px.x_min, max(0, bbox_px.y_min - 5))
            cv2.putText(
                frame,
                text,
                text_org,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    def _prepare_frame_for_display(self, frame: np.ndarray) -> np.ndarray:
        if self.window_width <= 0 or self.window_height <= 0:
            return frame

        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            return frame

        scale = min(self.window_width / width, self.window_height / height)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))

        resized = cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR,
        )

        if new_width == self.window_width and new_height == self.window_height:
            return resized

        canvas = np.zeros((self.window_height, self.window_width, 3), dtype=frame.dtype)
        x_offset = (self.window_width - new_width) // 2
        y_offset = (self.window_height - new_height) // 2
        canvas[
            y_offset : y_offset + new_height,
            x_offset : x_offset + new_width,
        ] = resized
        return canvas

    def _on_pose(self, msg: PoseStamped) -> None:
        self.current_pose = msg

    def _on_odom(self, msg: Odometry) -> None:
        pose_msg = PoseStamped()
        pose_msg.header = msg.header
        pose_msg.pose = msg.pose.pose
        self._on_pose(pose_msg)

    def _on_scan(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _on_resume_topic(self, msg: Bool) -> None:
        self.last_resume_command = msg.data
        # True means explore should be active; False implies paused
        self.explore_paused = not msg.data

    def _transition_to(self, new_state: "RobotState") -> None:
        prev_state = self.state
        if prev_state is not None:
            prev_state.on_exit(new_state)
            self.get_logger().info(
                f"State transition: {prev_state.name} -> {new_state.name}"
            )
        else:
            self.get_logger().info(f"State transition: None -> {new_state.name}")
        self.state = new_state
        self.state.on_enter(prev_state)

    def _send_cmd_vel(self, linear_x: float, angular_z: float) -> None:
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(msg)

    def stop_robot(self) -> None:
        self._send_cmd_vel(0.0, 0.0)

    def is_pose_far_from_known_boxes(self, radius: float) -> bool:
        if not self.detected_box_positions:
            return True
        pose = self.current_pose
        if pose is None:
            # Without pose information we optimistically assume it's new to avoid missing detections
            return True
        x = pose.pose.position.x
        y = pose.pose.position.y
        for estimate in self.detected_box_positions:
            dx = estimate.position[0] - x
            dy = estimate.position[1] - y
            if math.hypot(dx, dy) < radius:
                return False
        return True

    def record_box_estimate(self, estimate: BoxWorldEstimate) -> None:
        # Avoid duplicates within the radius threshold
        for existing in self.detected_box_positions:
            if math.hypot(
                existing.position[0] - estimate.position[0],
                existing.position[1] - estimate.position[1],
            ) < self.box_duplicate_radius:
                return
        self.detected_box_positions.append(estimate)
        # Log when boxes are recorded to provide operator feedback
        count = len(self.detected_box_positions)
        if count == 1:
            self.get_logger().info("first box detected !!!!")
        else:
            self.get_logger().info(f"Recorded box #{count}")
        if estimate.associated_label:
            self.found_associated_labels.add(estimate.associated_label)
        if len(self.detected_box_positions) > self.max_detected_boxes:
            self.detected_box_positions = self.detected_box_positions[-self.max_detected_boxes :]

    def estimate_forward_box_position(self) -> Optional[BoxWorldEstimate]:
        if self.current_pose is None:
            self.get_logger().warning("Cannot estimate box position without pose data")
            return None
        if self.latest_scan is None:
            self.get_logger().warning("Cannot estimate box position without LaserScan data")
            return None

        scan = self.latest_scan
        if not scan.ranges:
            self.get_logger().warning("LaserScan contains no ranges")
            return None
        if scan.angle_increment == 0.0:
            self.get_logger().warning("LaserScan angle_increment is zero; cannot compute forward index")
            return None

        zero_index = int(round((0.0 - scan.angle_min) / scan.angle_increment))
        zero_index = max(0, min(zero_index, len(scan.ranges) - 1))
        distance = scan.ranges[zero_index]
        if not math.isfinite(distance):
            self.get_logger().warning("Forward LaserScan measurement is not finite")
            return None

        pose = self.current_pose.pose
        orientation = pose.orientation
        # Convert quaternion to yaw (Z rotation)
        siny_cosp = 2.0 * (orientation.w * orientation.z + orientation.x * orientation.y)
        cosy_cosp = 1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        x = pose.position.x + distance * math.cos(yaw)
        y = pose.position.y + distance * math.sin(yaw)
        timestamp = self.get_clock().now().nanoseconds / 1e9
        return BoxWorldEstimate(position=(x, y), range_m=distance, timestamp=timestamp)

    def target_detections(self, detections: List[DetectionResult]) -> List[DetectionResult]:
        return [det for det in detections if det.label == self.target_label]

    def match_context_label(
        self, target: DetectionResult, detections: List[DetectionResult]
    ) -> Optional[str]:
        if not self.associated_labels:
            return None
        target_center = target.bbox.center()
        tolerance = self.context_center_tolerance_px
        for detection in detections:
            if detection.label not in self.associated_labels:
                continue
            ctx_center = detection.bbox.center()
            if math.hypot(target_center[0] - ctx_center[0], target_center[1] - ctx_center[1]) <= tolerance:
                return detection.label
        return None

    def _publish_resume(self, reason: Optional[str] = None) -> None:
        msg = Bool()
        msg.data = True
        self.resume_pub.publish(msg)
        self.explore_paused = False
        self.last_resume_command = True
        if reason:
            self.get_logger().info(f"Resumed explore_lite ({reason})")
        else:
            self.get_logger().info("Resumed explore_lite")

    def _publish_pause(self, reason: Optional[str] = None) -> None:
        msg = Bool()
        msg.data = False
        self.resume_pub.publish(msg)
        self.explore_paused = True
        self.last_resume_command = False
        if reason:
            self.get_logger().info(f"Paused explore_lite ({reason})")
        else:
            self.get_logger().info(f"Paused explore_lite for target '{self.target_label}'")

    def _terminate_processes(self) -> None:
        for name, process in self.launched_processes:
            if process.poll() is not None:
                continue
            self.get_logger().info(f"Stopping {name} launch")
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                process.wait(timeout=5)
            except Exception as exc:
                self.get_logger().warning(f"Failed to terminate {name}: {exc}")
        self.launched_processes.clear()

    def destroy_node(self) -> bool:
        self.stop_robot()
        if self.show_window:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
        self._terminate_processes()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BoxMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()


class RobotState(ABC):
    def __init__(self, node: BoxMonitorNode) -> None:
        self.node = node

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    def on_enter(self, previous: Optional["RobotState"]) -> None:
        self.node.get_logger().info(f"Entering state: {self.name}")

    def on_exit(self, next_state: Optional["RobotState"]) -> None:
        pass

    @abstractmethod
    def handle(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional["RobotState"]:
        ...


class ExploreState(RobotState):
    def __init__(self, node: BoxMonitorNode) -> None:
        super().__init__(node)
        self.consecutive_frames = 0

    @property
    def name(self) -> str:
        return "Explore"

    def on_enter(self, previous: Optional[RobotState]) -> None:
        super().on_enter(previous)
        self.consecutive_frames = 0
        self.node._publish_resume("exploration active")

    def handle(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional[RobotState]:
        target_detections = self.node.target_detections(detections)
        if target_detections:
            best_detection = max(target_detections, key=lambda det: det.confidence)
            context_label = self.node.match_context_label(best_detection, detections)
            if context_label is None:
                self.node.get_logger().debug(
                    "Box detected without associated label in vicinity; continuing exploration"
                )
                self.consecutive_frames = 0
                return None
            if context_label in self.node.found_associated_labels:
                self.node.get_logger().info(
                    f"Skipping box because associated label '{context_label}' already recorded"
                )
                self.consecutive_frames = 0
                return None
            self.consecutive_frames += 1
            if self.consecutive_frames >= self.node.detection_frames_required:
                if self.node.is_pose_far_from_known_boxes(self.node.box_duplicate_radius):
                    return ApproachBoxState(self.node, best_detection, context_label)
                else:
                    self.node.get_logger().debug(
                        "Ignoring detection near previously estimated box position"
                    )
        else:
            self.consecutive_frames = 0
        return None


class ApproachBoxState(RobotState):
    def __init__(
        self,
        node: BoxMonitorNode,
        initial_detection: DetectionResult,
        associated_label: Optional[str],
    ) -> None:
        super().__init__(node)
        self.last_detection = initial_detection
        self.last_detection_time = node.get_clock().now().nanoseconds / 1e9
        self.frames_with_detection = 0
        self.associated_label = associated_label

    @property
    def name(self) -> str:
        return "ApproachBox"

    def on_enter(self, previous: Optional[RobotState]) -> None:
        super().on_enter(previous)
        self.frames_with_detection = 0
        self.node._publish_pause("approaching detected box")

    def handle(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional[RobotState]:
        target = self._select_target_detection(detections)
        if target is not None:
            self.last_detection = target
            self.last_detection_time = timestamp
            context_label = self.node.match_context_label(target, detections)
            if context_label is not None:
                self.associated_label = context_label
            self.frames_with_detection += 1
            if self.frames_with_detection == 1:
                self.node.get_logger().info("Target box locked; stopping to record")
            self._drive_towards_target(frame, target)
            if self._is_close_enough(frame, target):
                self.node.stop_robot()
                return EstimateBoxPositionState(self.node, self.associated_label)
            if self.frames_with_detection >= self.node.approach_detection_frames:
                self.node.get_logger().info(
                    "Sustained detection reached; recording box without getting closer"
                )
                self.node.stop_robot()
                return EstimateBoxPositionState(self.node, self.associated_label)
            return None

        self.frames_with_detection = 0
        if timestamp - self.last_detection_time > self.node.approach_lost_timeout:
            self.node.stop_robot()
            self.node._publish_resume("box lost; resuming exploration")
            return ExploreState(self.node)
        # Allow a short grace period to reacquire
        self.node.stop_robot()
        return None

    def _select_target_detection(
        self, detections: List[DetectionResult]
    ) -> Optional[DetectionResult]:
        target_detections = self.node.target_detections(detections)
        if not target_detections:
            return None
        return max(target_detections, key=lambda det: det.confidence)

    def _drive_towards_target(
        self, frame: np.ndarray, detection: DetectionResult
    ) -> None:
        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            return
        bbox = detection.bbox
        bbox_center_x = (bbox.x_min + bbox.x_max) / 2.0
        frame_center_x = width / 2.0
        center_error = (frame_center_x - bbox_center_x) / frame_center_x
        angular_z = self.node.approach_angular_gain * center_error
        angular_z = float(np.clip(angular_z, -1.0, 1.0))

        bbox_area = (bbox.x_max - bbox.x_min) * (bbox.y_max - bbox.y_min)
        frame_area = height * width
        fill_ratio = bbox_area / frame_area if frame_area > 0 else 0.0
        linear_x = float(
            np.clip(
                self.node.approach_linear_speed * (1.0 - fill_ratio),
                0.0,
                self.node.approach_linear_speed,
            )
        )

        self.node._send_cmd_vel(linear_x, angular_z)

    def _is_close_enough(self, frame: np.ndarray, detection: DetectionResult) -> bool:
        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            return False
        bbox = detection.bbox
        bbox_area = (bbox.x_max - bbox.x_min) * (bbox.y_max - bbox.y_min)
        frame_area = height * width
        if frame_area <= 0:
            return False
        fill_ratio = bbox_area / frame_area
        return fill_ratio >= self.node.box_fill_ratio_threshold


class EstimateBoxPositionState(RobotState):
    def __init__(self, node: BoxMonitorNode, associated_label: Optional[str]) -> None:
        super().__init__(node)
        self.entry_time = node.get_clock().now().nanoseconds / 1e9
        self.estimate_attempted = False
        self.timeout = self.entry_time + node.estimate_wait_seconds + 2.0
        self.associated_label = associated_label

    @property
    def name(self) -> str:
        return "EstimateBox"

    def on_enter(self, previous: Optional[RobotState]) -> None:
        super().on_enter(previous)
        self.node.stop_robot()
        self.node._publish_pause("estimating box position")

    def handle(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional[RobotState]:
        if timestamp - self.entry_time < self.node.estimate_wait_seconds:
            self.node.stop_robot()
            return None

        if not self.estimate_attempted:
            estimate = self.node.estimate_forward_box_position()
            if estimate is None:
                if timestamp > self.timeout:
                    self.node.get_logger().error(
                        "Timed out while estimating box position; resuming exploration"
                    )
                    self.node._publish_resume("estimation timeout")
                    return ExploreState(self.node)
                self.node.get_logger().warning(
                    "Awaiting pose/scan data to estimate box position"
                )
                return None
            self.estimate_attempted = True
            estimate.associated_label = self.associated_label
            self.node.record_box_estimate(estimate)
            if len(self.node.detected_box_positions) >= self.node.max_detected_boxes:
                return CompleteState(self.node)
            self.node._publish_resume("box recorded; resume explore")
            return ExploreState(self.node)

        return None


class CompleteState(RobotState):
    @property
    def name(self) -> str:
        return "Complete"

    def __init__(self, node: BoxMonitorNode) -> None:
        super().__init__(node)

    def on_enter(self, previous: Optional[RobotState]) -> None:
        super().on_enter(previous)
        self.node.stop_robot()
        self.node._publish_pause("all boxes located; waiting indefinitely")

    def handle(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional[RobotState]:
        return None
