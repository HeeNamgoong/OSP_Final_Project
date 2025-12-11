"""ROS 2 node to visualize YOLO detections and control explore_lite.
# ToDo
# 박스 탐지시 무지성 박치기 방지 로직 추가
    # 아이디어 1) 현재 로봇 위치를 box1_x_min/max , box1_y_min/max 저장해두고 일정 범주 값 안에 있으면 같은 박스로 처리
    # 아이디어 2) explore_resume topic을 플래그로 사용하여 박스 접근시 and 조건으로 걸면
        if true ) 자율 탐색 중 박스 발견한 케이스
        else ) 박스 접근 중 박스 재탐지 케이스니 box 접근 해제
# cup, bottle 탐지 시 사진 찍는 로직 추가
    # 아이디어 1) handle은 spin으로 계속 호출되니 분기 하나 추가하여 설정
# fusion 하고 x,y 좌표 받아서 새로운 박스인지 확인하는 로직 추가
    # 성준이 화이팅
    # 얘도 x,y 받아서 radius or 오차 보정할 임의의 값으로 x,y min,x 정해서 주변부 재탐지 방지


"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
import shlex
import signal
import subprocess
import time
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
import rclpy.duration
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist, TwistStamped
from std_msgs.msg import Bool
from sensor_msgs.msg import CameraInfo, Image
from yolo_msgs.msg import DetectionArray
from obstacle_detector.msg import Obstacles, CircleObstacle

# pkg for search algorithm
import math
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped, Quaternion, PoseArray, Pose, Point
from nav2_msgs.action import NavigateToPose
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener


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

    def area(self) -> float:
        return max(0, self.x_max - self.x_min) * max(0, self.y_max - self.y_min)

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

    @classmethod
    def from_center_size(
        cls,
        center_x: float,
        center_y: float,
        size_x: float,
        size_y: float,
        frame_width: int,
        frame_height: int,
    ) -> Optional["BoundingBoxPixels"]:
        if frame_width <= 0 or frame_height <= 0:
            return None
        half_w = max(0.0, size_x / 2.0)
        half_h = max(0.0, size_y / 2.0)
        x_min = int(max(0, min(frame_width - 1, round(center_x - half_w))))
        x_max = int(max(0, min(frame_width - 1, round(center_x + half_w))))
        y_min = int(max(0, min(frame_height - 1, round(center_y - half_h))))
        y_max = int(max(0, min(frame_height - 1, round(center_y + half_h))))
        if x_max <= x_min or y_max <= y_min:
            return None
        return cls(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


@dataclass
class DetectionResult:
    bbox: BoundingBoxPixels
    label: str
    confidence: float


class BoxMonitorNode(Node):
    """Subscribe to YOLO outputs, draw bounding boxes and stop explore_lite when needed."""

    def __init__(self) -> None:
        super().__init__("box_monitor")

        if not self.has_parameter("use_sim_time"):
            self.declare_parameter("use_sim_time", False)
        self.resume_topic = self.declare_parameter(
            "resume_topic", "/explore/resume"
        ).value
        self.detections_topic = self.declare_parameter(
            "detections_topic", "/yolo/detections"
        ).value
        self.target_label = self.declare_parameter("target_label", "box").value
        
        self.image_width_px = 0
        self.image_height_px = 0
        self.camera_info_received = False
        self.create_subscription(
            CameraInfo,
            '/oakd/rgb/preview/camera_info',
            self.camera_info_callback,
            10
        )

        self.detection_frames_required = int(
            self.declare_parameter("consecutive_frames", 10).value
        )
        self.box_fill_ratio_threshold = float(
            self.declare_parameter("box_fill_ratio_threshold", 0.1).value
        )
        self.min_fill_ratio_to_track = float(
            self.declare_parameter("min_fill_ratio_to_track", 0.05).value
        )
        self.approach_linear_speed = float(
            self.declare_parameter("approach_linear_speed", 0.23).value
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
        self.cmd_vel_topic = self.declare_parameter("cmd_vel_topic", "/cmd_vel").value
        # [DISABLED] 다른 노드 자동 실행 비활성화 - box_monitor_node만 단독 실행
        # 원래 기본값: True → False로 변경
        self.manage_stack = bool(self.declare_parameter("manage_stack", False).value)
        self.setup_script_path = self.declare_parameter("setup_script_path", "/home/mair/ros2_yolo_ws/install/setup.bash").value
        self.sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
# launch 관련 파라미터 선언 시작
        # self.slam_launch_cmd = self.declare_parameter(
        #     "slam_launch_cmd", "ros2 launch turtlebot4_navigation slam.launch.py"
        # ).value
        # self.slam_wait_topic = self.declare_parameter("slam_wait_topic", "/map").value
        # self.slam_wait_timeout = float(
        #     self.declare_parameter("slam_wait_timeout", 60.0).value
        # )
        # self.nav2_launch_cmd = self.declare_parameter(
        #     "nav2_launch_cmd", "ros2 launch turtlebot4_navigation nav2.launch.py"
        # ).value
        # self.nav2_wait_topic = self.declare_parameter(
        #     "nav2_wait_topic", "/navigate_to_pose/_action/status"
        # ).value
        # self.nav2_wait_timeout = float(
        #     self.declare_parameter("nav2_wait_timeout", 60.0).value
        # )
        # self.explore_launch_cmd = self.declare_parameter(
        #     "explore_launch_cmd", "ros2 launch explore_lite explore.launch.py"
        # ).value
        # self.explore_wait_topic = self.declare_parameter(
        #     "explore_wait_topic", self.resume_topic
        # ).value
        # self.explore_wait_timeout = float(
        #     # Edited by asher to increase timeout for explore launch from 60 to 120
        #     self.declare_parameter("explore_wait_timeout", 120.0).value
        # )
        # self.yolo_launch_cmd = self.declare_parameter("yolo_launch_cmd", "ros2 launch yolo_bringup yolo.launch.py").value
        # self.yolo_wait_topic = self.declare_parameter(
        #     "yolo_wait_topic", self.detections_topic
        # ).value
        # self.yolo_wait_timeout = float(
        #     self.declare_parameter("yolo_wait_timeout", 30.0).value
        # )
        # self.launch_poll_period = float(
        #     self.declare_parameter("launch_poll_period", 0.5).value
        # )
        # self.sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
        # self.launch_in_terminals = bool(
        #     self.declare_parameter("launch_in_terminals", True).value
        # )
        # self.launch_working_directory = self.declare_parameter(
        #     "launch_working_directory",
        #     "/home/mair/ros2_yolo_ws",
        # ).value
        # self.launch_visualizer = bool(
        #     self.declare_parameter("launch_visualizer", True).value
        # )
        # self.launch_obstacle_detector = bool(
        #     self.declare_parameter("launch_obstacle_detector", True).value
        # )
        # self.launch_fusion_node = bool(
        #     self.declare_parameter("launch_fusion_node", True).value
        # )
        # self.slam_working_directory = self.declare_parameter(
        #     "slam_working_directory",
        #     "/home/mair/ros2_yolo_ws",
        # ).value
        # self.nav2_working_directory = self.declare_parameter(
        #     "nav2_working_directory",
        #     "/home/mair/ros2_yolo_ws",
        # ).value
        # self.explore_working_directory = self.declare_parameter(
        #     "explore_working_directory",
        #     "/home/mair/explore_lite",
        # ).value
        # self.yolo_working_directory = self.declare_parameter(
        #     "yolo_working_directory",
        #     "/home/mair/ros2_yolo_ws/src/yolo_ros",
        # ).value
        # self.visualizer_launch_cmd = self.declare_parameter(
        #     "visualizer_launch_cmd",
        #     "ros2 run rqt_image_view rqt_image_view /yolo/dbg_image",
        # ).value
        # self.obstacle_launch_cmd = self.declare_parameter(
        #     "obstacle_launch_cmd",
        #     "ros2 launch obstacles_detector obstacle_extractor.launch.py",
        # ).value
        # self.obstacle_wait_topic = self.declare_parameter(
        #     "obstacle_wait_topic",
        #     "",
        # ).value
        # self.obstacle_wait_timeout = float(
        #     self.declare_parameter("obstacle_wait_timeout", 30.0).value
        # )
        # self.obstacle_working_directory = self.declare_parameter(
        #     "obstacle_working_directory",
        #     self.launch_working_directory,
        # ).value
        # self.obstacle_setup_script_path = self.declare_parameter(
        #     "obstacle_setup_script_path",
        #     self.setup_script_path,
        # ).value
        # self.fusion_launch_cmd = self.declare_parameter(
        #     "fusion_launch_cmd",
        #     "ros2 run cam_lidar_fusion fusion_node",
        # ).value
        # self.fusion_wait_topic = self.declare_parameter(
        #     "fusion_wait_topic",
        #     "",
        # ).value
        # self.fusion_wait_timeout = float(
        #     self.declare_parameter("fusion_wait_timeout", 30.0).value
        # )
        # self.fusion_working_directory = self.declare_parameter(
        #     "fusion_working_directory",
        #     self.launch_working_directory,
        # ).value
        # self.fusion_setup_script_path = self.declare_parameter(
        #     "fusion_setup_script_path",
        #     self.setup_script_path,
        # ).value
        # self.slam_setup_script_path = self.declare_parameter(
        #     "slam_setup_script_path",
        #     self.setup_script_path,
        # ).value
        # self.nav2_setup_script_path = self.declare_parameter(
        #     "nav2_setup_script_path",
        #     self.setup_script_path,
        # ).value
        # self.explore_setup_script_path = self.declare_parameter(
        #     "explore_setup_script_path",
        #     "install/setup.bash",
        # ).value
        # self.yolo_setup_script_path = self.declare_parameter(
        #     "yolo_setup_script_path",
        #     self.setup_script_path,
        # ).value
        # self.visualizer_wait_topic = self.declare_parameter(
        #     "visualizer_wait_topic",
        #     "",
        # ).value
        # self.visualizer_wait_timeout = float(
        #     self.declare_parameter("visualizer_wait_timeout", 10.0).value
        # )
        # self.visualizer_working_directory = self.declare_parameter(
        #     "visualizer_working_directory",
        #     self.launch_working_directory,
        # ).value
        # self.visualizer_setup_script_path = self.declare_parameter(
        #     "visualizer_setup_script_path",
        #     self.setup_script_path,
        # ).value
        # self.slam_pre_commands = self._parse_pre_commands("slam_pre_commands")
        # self.nav2_pre_commands = self._parse_pre_commands("nav2_pre_commands")
        # self.explore_pre_commands = self._parse_pre_commands("explore_pre_commands")
        # self.yolo_pre_commands = self._parse_pre_commands("yolo_pre_commands")
        # self.obstacle_pre_commands = self._parse_pre_commands(
        #     "obstacle_pre_commands"
        # )
        # self.fusion_pre_commands = self._parse_pre_commands("fusion_pre_commands")
        # self.visualizer_pre_commands = self._parse_pre_commands(
        #     "visualizer_pre_commands"
        # )
        # self.terminal_command_template = self.declare_parameter(
        #     "terminal_command_template",
        #     "gnome-terminal --title {name} -- bash -lc {command}",
        # ).value

        # self.explore_paused = False
        # self.last_resume_command: Optional[bool] = None
        # self.launched_processes: List[Tuple[str, subprocess.Popen]] = []
# launch 관련 파라미터 선언 끝
        
        # Box detection and fusion tracking
        self.detected_boxes: List[CircleObstacle] = []
        self.box_poses: List[Tuple[float, float]] = []
        self.margin = 0.5  # meters - threshold for considering boxes as duplicates
        self.latest_fusion_circle: Optional[CircleObstacle] = None  # Most recent fusion result
        self.inspected_box_count = 0  # 8방 탐색 완료한 박스 개수
        self.required_box_count = 2  # 미션 완료에 필요한 박스 개수
        
        # 저장된 박스 근처에서 감지 무시를 위한 거리 임계값
        self.ignore_near_saved_box_distance = float(
            self.declare_parameter("ignore_near_saved_box_distance", 2.0).value
        )
        
        self.launched_processes: List[Tuple[str, subprocess.Popen]] = []
        
        # TF2 for robot position
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # 8-direction inspection parameters
        # 0.35 -> 0.2

        self.inspection_margin = float(
            self.declare_parameter("inspection_margin", 0.5).value
        )
        self.default_box_radius = float(
            self.declare_parameter("default_box_radius", 0.3).value
        )
        self.navigate_action_name = self.declare_parameter(
            "navigate_action_name", "navigate_to_pose"
        ).value
        self.nav_server_wait_timeout = float(
            self.declare_parameter("nav_server_wait_timeout", 5.0).value
        )
        self.navigation_timeout = float(
            self.declare_parameter("navigation_timeout", 45.0).value
        )
        
        # Nav2 action client for 8-direction inspection
        self.nav_client = ActionClient(self, NavigateToPose, self.navigate_action_name)
        
        # Publishers for inspection visualization
        self.inspection_pose_pub = self.create_publisher(
            PoseArray, "/box_inspection_poses", 10
        )
        self.inspection_marker_pub = self.create_publisher(
            MarkerArray, "/box_inspection_markers", 10
        )

        # Image saving for cup/bottle detection during inspection
        self.cv_bridge = CvBridge()
        self.save_image_flag = False
        self.save_image_label = ""
        self.image_save_dir = self.declare_parameter(
            "image_save_dir", os.path.expanduser("~/ros2_yolo_ws/saved_detection_images")
        ).value
        os.makedirs(self.image_save_dir, exist_ok=True)
        
        self.debug_image_sub = self.create_subscription(
            Image,
            '/yolo/dbg_image',
            self._on_debug_image,
            self.sensor_qos,
        )

        # Subscribe to fusion output. fusion_node currently publishes an Obstacles
        # message containing one or more CircleObstacle entries in `circles`.
        # Subscribe to the wrapper type and extract the latest circle in the callback.
        self.fusion_obstacle_seb = self.create_subscription(
            Obstacles,
            '/box_world_pose',
            self.fusion_callback,
            10
        )
        self.cmd_vel_pub = self.create_publisher(TwistStamped, self.cmd_vel_topic, 10)
        self.resume_pub = self.create_publisher(Bool, self.resume_topic, 10)
        self.resume_sub = self.create_subscription(
            Bool,
            self.resume_topic,
            self._on_resume_topic,
            10,
        )
        self.detections_sub = self.create_subscription(
            DetectionArray,
            self.detections_topic,
            self._on_detection_array,
            self.sensor_qos,
        )

        self.state: Optional["RobotState"] = None
        self._transition_to(ExploreState(self))

        # Periodic state tick to allow states to progress even when
        # YOLO detection messages are sparse. This ensures InspectBoxState
        # sees navigation result changes and timeouts without depending
        # solely on incoming DetectionArray messages.
        self._state_timer = self.create_timer(0.5, self._state_tick)

        # if self.manage_stack:
        #     self._orchestrate_stack()

        self.get_logger().info(
            "box_monitor node started. Waiting for detections to trigger ApproachBox state",
        )

# launch 관련 메소드 시작
    # def _parse_pre_commands(self, param_name: str) -> List[str]:
    #     value = self.declare_parameter(param_name, "").value
    #     commands: List[str] = []
    #     if isinstance(value, str):
    #         for chunk in value.split("&&"):
    #             chunk = chunk.strip()
    #             if chunk:
    #                 commands.append(chunk)
    #     elif isinstance(value, (list, tuple)):
    #         for item in value:
    #             if isinstance(item, str):
    #                 chunk = item.strip()
    #             if chunk:
    #                 commands.append(chunk)
    #     return commands
# launch 관련 메소드 끝

    def _orchestrate_stack(self) -> None:
        steps = [
            {
                "name": "YOLO",
                "command": self.yolo_launch_cmd,
                "wait_topic": self.yolo_wait_topic,
                "timeout": self.yolo_wait_timeout,
                "working_dir": self.yolo_working_directory,
                "setup_script": self.yolo_setup_script_path,
                "pre_commands": self.yolo_pre_commands,
            },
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

        if self.launch_obstacle_detector and self.obstacle_launch_cmd:
            steps.append(
                {
                    "name": "Obstacle Detector",
                    "command": self.obstacle_launch_cmd,
                    "wait_topic": self.obstacle_wait_topic,
                    "timeout": self.obstacle_wait_timeout,
                    "working_dir": self.obstacle_working_directory,
                    "setup_script": self.obstacle_setup_script_path,
                    "pre_commands": self.obstacle_pre_commands,
                }
            )

        if self.launch_fusion_node and self.fusion_launch_cmd:
            steps.append(
                {
                    "name": "Cam-LiDAR Fusion",
                    "command": self.fusion_launch_cmd,
                    "wait_topic": self.fusion_wait_topic,
                    "timeout": self.fusion_wait_timeout,
                    "working_dir": self.fusion_working_directory,
                    "setup_script": self.fusion_setup_script_path,
                    "pre_commands": self.fusion_pre_commands,
                }
            )

        if self.launch_visualizer and self.visualizer_launch_cmd:
            steps.append(
                {
                    "name": "YOLO Debug Viewer",
                    "command": self.visualizer_launch_cmd,
                    "wait_topic": self.visualizer_wait_topic,
                    "timeout": self.visualizer_wait_timeout,
                    "working_dir": self.visualizer_working_directory,
                    "setup_script": self.visualizer_setup_script_path,
                    "pre_commands": self.visualizer_pre_commands,
                }
            )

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

# launch 관련 메소드 시작
    # def _prepare_launch_command(
    #     self,
    #     command: str,
    #     working_directory: Optional[str] = None,
    #     setup_script: Optional[str] = None,
    #     pre_commands: Optional[List[str]] = None,
    # ) -> str:
    #     parts: List[str] = []
    #     target_dir = working_directory or self.launch_working_directory
    #     if target_dir:
    #         parts.append(f"cd {shlex.quote(target_dir)}")

    #     script_path = setup_script if setup_script is not None else self.setup_script_path
    #     if script_path:
    #         effective_path = script_path
    #         if not os.path.isabs(effective_path) and target_dir:
    #             effective_path = os.path.join(target_dir, effective_path)
    #         parts.append(f"source {shlex.quote(effective_path)}")

    #     if pre_commands:
    #         parts.extend(pre_commands)

    #     parts.append(command)
    #     return " && ".join(parts)
# launch 관련 메소드 끝

# launch 관련 메소드 시작
    # def _build_launch_shell(self, base_command: str) -> str:
    #     return f"bash -lc {shlex.quote(base_command)}"
# launch 관련 메소드 끝

# launch 관련 메소드 시작
    # def _build_terminal_command(self, name: str, base_command: str) -> str:
    #     title = shlex.quote(name)
    #     command_with_shell = shlex.quote(f"{base_command}; exec bash")
    #     template = self.terminal_command_template
    #     if "{name}" not in template or "{command}" not in template:
    #         self.get_logger().warning(
    #             "terminal_command_template must contain {name} and {command}; falling back to defaults"
    #         )
    #         template = "gnome-terminal --title {name} -- bash -lc {command}"
    #     return template.format(name=title, command=command_with_shell)
# launch 관련 메소드 끝

# launch 관련 메소드 시작
    # def _spawn_process(
    #     self,
    #     name: str,
    #     command: str,
    #     working_directory: Optional[str] = None,
    #     setup_script: Optional[str] = None,
    #     pre_commands: Optional[List[str]] = None,
    # ) -> Optional[subprocess.Popen]:
    #     env = os.environ.copy()
    #     base_command = self._prepare_launch_command(
    #         command,
    #         working_directory=working_directory,
    #         setup_script=setup_script,
    #         pre_commands=pre_commands,
    #     )
    #     self.get_logger().info(f"[{name}] Prepared launch command: {base_command}")
    #     if self.launch_in_terminals:
    #         full_command = self._build_terminal_command(name, base_command)
    #     else:
    #         full_command = self._build_launch_shell(base_command)
    #     try:
    #         process = subprocess.Popen(
    #             full_command,
    #             shell=True,
    #             env=env,
    #             preexec_fn=os.setsid,
    #         )
    #     except FileNotFoundError as exc:
    #         self.get_logger().error(
    #             f"Terminal command not found while launching {name}: {exc}"
    #         )
    #         return None
    #     except Exception as exc:
    #         self.get_logger().error(f"Failed to spawn {name} process: {exc}")
    #         return None
# launch 관련 메소드 끝

        self.launched_processes.append((name, process))
        return process

# launch 관련 메소드 시작
    # def _wait_for_topic(self, topic_name: str, timeout: float) -> bool:
    #     if not topic_name:
    #         return True

    #     start = time.time()
    #     poll = max(0.1, self.launch_poll_period)
    #     while rclpy.ok():
    #         topics = {name for name, _ in self.get_topic_names_and_types()}
    #         if topic_name in topics:
    #             return True
    #         if timeout > 0 and (time.time() - start) > timeout:
    #             return False
    #         time.sleep(poll)
    #     return False
# launch 관련 메소드 끝

    def camera_info_callback(self, msg: CameraInfo) -> None:
        if not self.camera_info_received:
            self.image_width_px = msg.width
            self.image_height_px = msg.height
            self.camera_info_received = True
            self.get_logger().info(f"Camera info received: {self.image_width_px}x{self.image_height_px}")

    def _on_debug_image(self, msg: Image) -> None:
        """Debug image callback - save image when flag is set"""
        if not self.save_image_flag:
            return
        try:
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{self.save_image_label}_{timestamp}.jpg"
            filepath = os.path.join(self.image_save_dir, filename)
            cv2.imwrite(filepath, cv_image)
            self.get_logger().info(f"✓ Saved detection image: {filepath}")
        except Exception as e:
            self.get_logger().error(f"Failed to save debug image: {e}")
        finally:
            # Reset flag after saving
            self.save_image_flag = False
            self.save_image_label = ""

    def trigger_save_image(self, label: str) -> None:
        """Trigger image save with given label (called from states)"""
        self.save_image_label = label
        self.save_image_flag = True
        self.get_logger().info(f"Image save triggered for: {label}")

    def _on_detection_array(self, msg: DetectionArray) -> None:
        if not self.camera_info_received:
            return

        detections: List[DetectionResult] = []
        width = self.image_width_px
        height = self.image_height_px
        
        for detection in msg.detections:
            bbox_msg = detection.bbox
            bbox = BoundingBoxPixels.from_center_size(
                center_x=bbox_msg.center.position.x,
                center_y=bbox_msg.center.position.y,
                size_x=bbox_msg.size.x,
                size_y=bbox_msg.size.y,
                frame_width=width,
                frame_height=height,
            )
            if bbox is None:
                continue
            label = detection.class_name or str(detection.class_id)
            detections.append(
                DetectionResult(
                    bbox=bbox,
                    label=label,
                    confidence=float(detection.score),
                )
            )

        now = self.get_clock().now().nanoseconds / 1e9
        if self.state is not None:
            next_state = self.state.handle(detections, now)
            if next_state is not None:
                self._transition_to(next_state)

    def _state_tick(self) -> None:
        """Periodic tick that invokes the current state's handler with
        an empty detection list so states can handle timeouts, navigation
        status updates, and other asynchronous events.
        """
        now = self.get_clock().now().nanoseconds / 1e9
        if self.state is None:
            return
        try:
            next_state = self.state.handle([], now)
            if next_state is not None:
                self._transition_to(next_state)
        except Exception as exc:
            self.get_logger().error(f"Error during state tick: {exc}")

    def target_detections(self, detections: List[DetectionResult]) -> List[DetectionResult]:
        """타겟 라벨과 일치하고, 너무 멀지 않은 (fill_ratio가 최소값 이상인) 박스만 반환"""
        width = max(1, self.image_width_px)
        height = max(1, self.image_height_px)
        frame_area = width * height
        
        result = []
        for d in detections:
            if d.label != self.target_label:
                continue
            
            fill_ratio = d.bbox.area() / frame_area
            if fill_ratio < self.min_fill_ratio_to_track:
                self.get_logger().debug(
                    f"Ignoring distant box: fill_ratio={fill_ratio:.3f} < min={self.min_fill_ratio_to_track}"
                )
                continue
            
            result.append(d)
        
        return result
    
    def get_robot_position(self) -> Optional[Tuple[float, float]]:
        """TF를 통해 로봇의 현재 위치(map 기준)를 가져옴"""
        try:
            transform = self.tf_buffer.lookup_transform(
                'map',
                'base_link',
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.5)
            )
            x = transform.transform.translation.x
            y = transform.transform.translation.y
            return (x, y)
        except Exception as e:
            self.get_logger().debug(f"Could not get robot position: {e}")
            return None
    
    def is_near_saved_box(self) -> bool:
        """로봇이 저장된 박스 근처에 있는지 확인"""
        robot_pos = self.get_robot_position()
        if robot_pos is None:
            return False
        
        robot_x, robot_y = robot_pos
        
        for (box_x, box_y) in self.box_poses:
            distance = np.sqrt((robot_x - box_x)**2 + (robot_y - box_y)**2)
            if distance < self.ignore_near_saved_box_distance:
                self.get_logger().info(
                    f"Robot is near saved box at ({box_x:.2f}, {box_y:.2f}), "
                    f"distance={distance:.2f}m < {self.ignore_near_saved_box_distance}m. Ignoring detection."
                )
                return True
        
        return False
    
    def is_new_box(self, x, y):
        for pose in self.box_poses:
            ex_x, ex_y = pose[0], pose[1]

            distance = np.sqrt((x - ex_x)**2 + (y - ex_y)**2)
            
            if distance < self.margin:
                return False 
        return True

    def fusion_callback(self, msg: Obstacles) -> None:
        """Store only the latest fusion circle (from Obstacles.circles) for later validation.

        fusion_node publishes an `Obstacles` message containing one or more
        `CircleObstacle` entries in `msg.circles`. We extract the last/closest
        circle and store it in `self.latest_fusion_circle`.
        """
        if not msg or not getattr(msg, 'circles', None):
            self.get_logger().debug("Received empty Obstacles message (no circles)")
            return

        # Use the last circle entry (fusion_node sorts by distance and publishes
        # only the closest one inside the Obstacles message). Defensive check.
        circle = msg.circles[-1]
        self.latest_fusion_circle = circle
        x = circle.center.x
        y = circle.center.y
        self.get_logger().debug(
            f"Received fusion circle at x={x:.2f}, y={y:.2f}, radius={circle.radius:.2f}"
        )

    def save_latest_box_if_new(self) -> bool:
        """
        Save the latest fusion circle if it's a new box.
        Returns True if a new box was saved, False otherwise.
        """
        if self.latest_fusion_circle is None:
            self.get_logger().warn("No fusion circle available to save")
            return False
        
        x = self.latest_fusion_circle.center.x
        y = self.latest_fusion_circle.center.y
        
        if self.is_new_box(x, y):
            self.detected_boxes.append(self.latest_fusion_circle)
            self.box_poses.append((x, y))
            self.get_logger().info(
                f"✓ NEW Box SAVED at world position: x={x:.2f}, y={y:.2f}, "
                f"radius={self.latest_fusion_circle.radius:.2f}"
            )
            self.get_logger().info(f"Total unique boxes saved: {len(self.detected_boxes)}")
            # Clear after saving to prevent duplicate saves
            self.latest_fusion_circle = None
            return True
        else:
            self.get_logger().info(
                f"✗ Box at x={x:.2f}, y={y:.2f} already exists, not saving"
            )
            return False

    def _on_resume_topic(self, msg: Bool) -> None:
        self.last_resume_command = msg.data
        # True means explore should be active; False implies paused
        self.explore_paused = not msg.data

    def _transition_to(self, new_state: "RobotState") -> None:
        prev_state = self.state
        
        if prev_state is not None and type(prev_state).__name__ == type(new_state).__name__:
            self.get_logger().debug(
                f"Ignoring transition to same state type: {type(new_state).__name__}"
            )
            return
        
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
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = float(linear_x)
        msg.twist.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(msg)

    def stop_robot(self) -> None:
        self._send_cmd_vel(0.0, 0.0)

    def _publish_resume(self, reason: Optional[str] = None, log: bool = True) -> None:
        msg = Bool()
        msg.data = True
        self.resume_pub.publish(msg)
        self.explore_paused = False
        self.last_resume_command = True
        if log:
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
        self._terminate_processes()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BoxMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard interrupt received, shutting down...")
    except SystemExit:
        node.get_logger().info("🎉 Mission complete signal received, shutting down gracefully...")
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
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional["RobotState"]:
        ...


class ExploreState(RobotState):
    def __init__(self, node: BoxMonitorNode) -> None:
        super().__init__(node)
        self.consecutive_frames = 0
        self.last_resume_time = 0.0

    @property
    def name(self) -> str:
        return "Explore"

    def on_enter(self, previous: Optional[RobotState]) -> None:
        super().on_enter(previous)
        self.consecutive_frames = 0
        self.node._publish_resume("exploration active")
        self.last_resume_time = self.node.get_clock().now().nanoseconds / 1e9

    def handle(
        self,
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional[RobotState]:
        # Edited By asher : original value was 2
        if timestamp - self.last_resume_time > 10:
            self.node._publish_resume(log=False)
            self.last_resume_time = timestamp

        target_detections = self.node.target_detections(detections)
        if target_detections:
            # 로봇이 이미 저장된 박스 근처에 있으면 무시
            if self.node.is_near_saved_box():
                self.consecutive_frames = 0
                return None
            
            self.consecutive_frames += 1
            if self.consecutive_frames >= self.node.detection_frames_required:
                best_detection = max(target_detections, key=lambda det: det.confidence)
                return ApproachBoxState(self.node, best_detection)
        else:
            self.consecutive_frames = 0
        return None


class ApproachBoxState(RobotState):
    def __init__(self, node: BoxMonitorNode, initial_detection: DetectionResult) -> None:
        super().__init__(node)
        self.last_detection = initial_detection
        self.last_detection_time = node.get_clock().now().nanoseconds / 1e9
        self.frames_with_detection = 0

    @property
    def name(self) -> str:
        return "ApproachBox"

    def on_enter(self, previous: Optional[RobotState]) -> None:
        super().on_enter(previous)
        self.frames_with_detection = 0
        self.node._publish_pause("approaching detected box")


    def stop_robot_and_wait(self, duration=2.0, rate=10):
        """정지 명령을 duration초 동안 rate Hz로 반복 발행"""
        import time
        interval = 1.0 / rate
        end_time = time.time() + duration
        while time.time() < end_time:
            self.node._send_cmd_vel(0.0, 0.0)
            time.sleep(interval)

    def handle(
        self,
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional[RobotState]:
        target = self._select_target_detection(detections)
        if target is not None:
            self.last_detection = target
            self.last_detection_time = timestamp
            self.frames_with_detection += 1
            
            # Drive towards target while verifying
            self.drive_towards_target(target)
            
            if(self.is_close_enough(target)):
                self.stop_robot_and_wait()
                
                # Save the latest fusion box if it's new
                # call fusion for distinguish box
                saved = self.node.save_latest_box_if_new()
                # temporary set to true for testing 
                if saved:
                    self.node.get_logger().info(
                        "Approach complete. New box saved via sensor fusion pipeline"
                    )
                    
                    # 8방향 탐색 State로 전환
                    # box_poses에서 가장 최근 저장된 박스 좌표 사용
                    if self.node.box_poses:
                        latest_box = self.node.box_poses[-1]
                        box_x, box_y = latest_box[0], latest_box[1]
                        # radius는 detected_boxes에서 가져오거나 기본값 사용
                        box_radius = self.node.default_box_radius
                        if len(self.node.detected_boxes) > 0:
                            box_radius = self.node.detected_boxes[-1].radius or box_radius
                        
                        self.node.get_logger().info(
                            f"Starting 8-direction inspection around box at ({box_x:.2f}, {box_y:.2f})"
                        )
                        return InspectBoxState(self.node, box_x, box_y, box_radius)
                    else:
                        # 방어 코드: box_poses가 비어있는 비정상 상황
                        self.node.get_logger().error(
                            "Box saved but box_poses is empty! This should not happen."
                        )

                else:
                    self.node.get_logger().info(
                        "Approach complete. Box was duplicate or no fusion data available. "
                        "Resuming exploration to find new boxes."
                    )
                
                # Resume exploration to find more boxes
                self.node._publish_resume("box approach complete, resuming exploration")
                return ExploreState(self.node)
            
            if self.frames_with_detection >= self.node.approach_detection_frames:
                self.node.get_logger().info(
                    "Sustained detection reached; transitioning to EstimateBoxPosition"
                )

                # Edited by asher
                # it seems like estimateboxposition is not working properly
                #return EstimateBoxPositionState(self.node, target)
            
            return None

        self.frames_with_detection = 0
        if timestamp - self.last_detection_time > self.node.approach_lost_timeout:
            self.node.stop_robot()
            self.node._publish_resume("box lost; resuming exploration")
            return ExploreState(self.node)
        
        # Coasting or stopping if detection missed briefly
        # self.node.stop_robot()
        return None

    def _select_target_detection(
        self, detections: List[DetectionResult]
    ) -> Optional[DetectionResult]:
        target_detections = self.node.target_detections(detections)
        if not target_detections:
            return None
        return max(target_detections, key=lambda det: det.confidence)

    def drive_towards_target(self, detection: DetectionResult) -> None:
        width = max(1, self.node.image_width_px)
        height = max(1, self.node.image_height_px)
        bbox = detection.bbox
        bbox_center_x = (bbox.x_min + bbox.x_max) / 2.0
        frame_center_x = width / 2.0
        center_error = (frame_center_x - bbox_center_x) / frame_center_x
        angular_z = self.node.approach_angular_gain * center_error
        angular_z = float(np.clip(angular_z, -1.0, 1.0))

        
        frame_area = width * height
        fill_ratio = detection.bbox.area() / frame_area
        linear_x = float(
            np.clip(
                self.node.approach_linear_speed * (1.0 - fill_ratio),
                0.0,
                self.node.approach_linear_speed,
            )
        )

        # 디버그 로그 (필요시 주석 해제)
        # self.node.get_logger().debug(
        #     f"Driving: lin={linear_x:.2f}, ang={angular_z:.2f}, fill={fill_ratio:.2f}"
        # )
        self.node._send_cmd_vel(linear_x, angular_z)
        # self.node._send_cmd_vel(linear_x*10, 0)a

    def is_close_enough(self, detection: DetectionResult) -> bool:
        width = max(1, self.node.image_width_px)
        height = max(1, self.node.image_height_px)
        frame_area = width * height
        fill_ratio = detection.bbox.area() / frame_area
        return fill_ratio >= self.node.box_fill_ratio_threshold


class InspectBoxState(RobotState):
    """
    8방향 순회하며 박스 주변을 탐색하는 State.
    각 방향에서 cup/bottle 등을 감지할 수 있음.
    """
    
    def __init__(self, node: BoxMonitorNode, box_x: float, box_y: float, box_radius: float = 0.3) -> None:
        super().__init__(node)
        self.box_x = box_x
        self.box_y = box_y
        self.box_radius = box_radius

        self.targets = ["cup", "bottle"]
        
        # Navigation state
        self.inspection_points: List[PoseStamped] = []
        self.current_point_index: int = -1
        self.nav_goal_handle = None
        self.nav_result_future = None
        self.nav_send_time: Optional[float] = None
        self.nav_status: str = "idle"  # idle, sending, active, succeeded, failed, rejected, canceled
        
        # 중복 count 증가 방지 플래그
        self.inspection_completed = False
        
    @property
    def name(self) -> str:
        return "InspectBox"
    
    def on_enter(self, previous: Optional[RobotState]) -> None:
        super().on_enter(previous)
        self.node.stop_robot()
        self.node._publish_pause("inspecting box with 8-direction search")
        
        # Nav2 서버 확인
        self.node.get_logger().info("Checking Nav2 action server availability...")
        if not self.node.nav_client.wait_for_server(timeout_sec=3.0):
            self.node.get_logger().error(
                "❌ Nav2 action server not available! "
                "Make sure nav2 is running. Returning to ExploreState."
            )
            # Nav2가 없으면 바로 ExploreState로 돌아가도록 플래그 설정
            self.inspection_completed = True
            return
        self.node.get_logger().info("✓ Nav2 action server is available.")
        
        # Compute 8 inspection poses around the box
        self.inspection_points = self._compute_inspection_poses()
        self.current_point_index = -1
        self.nav_status = "idle"
        self.inspection_completed = False  # 명시적 초기화
        
        self.node.get_logger().info(
            f"InspectBoxState: Generated {len(self.inspection_points)} inspection poses "
            f"around box at ({self.box_x:.2f}, {self.box_y:.2f})"
        )
        
        # Publish visualization
        self._publish_inspection_markers()
        
        # Start navigation to first point
        self._dispatch_next_nav_point()
    
    def on_exit(self, next_state: Optional[RobotState]) -> None:
        self._reset_navigation_state()
        super().on_exit(next_state)
    
    def _quaternion_from_yaw(self, yaw: float) -> Quaternion:
        half = yaw * 0.5
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = math.sin(half)
        q.w = math.cos(half)
        return q
    
    def _make_pose_stamped(self, x: float, y: float, yaw: float) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = 0.0
        pose.pose.orientation = self._quaternion_from_yaw(yaw)
        return pose
    
    def _compute_inspection_poses(self) -> List[PoseStamped]:
        """8방향 검사 포즈 생성 (박스 중심 주위)"""
        offset = self.box_radius + self.node.inspection_margin
        poses: List[PoseStamped] = []
        
        for idx in range(8):
            angle = idx * (math.pi / 4.0)  # 45도씩
            px = self.box_x + offset * math.cos(angle)
            py = self.box_y + offset * math.sin(angle)
            # 박스 중심을 바라보는 yaw
            yaw = math.atan2(self.box_y - py, self.box_x - px)
            poses.append(self._make_pose_stamped(px, py, yaw))
        
        return poses
    
    def _publish_inspection_markers(self) -> None:
        """RViz 시각화를 위한 마커 발행"""
        now = self.node.get_clock().now().to_msg()
        arr = MarkerArray()
        
        # 박스 중심 마커
        center_marker = Marker()
        center_marker.header.frame_id = "map"
        center_marker.header.stamp = now
        center_marker.ns = "box_inspection"
        center_marker.id = 0
        center_marker.type = Marker.SPHERE
        center_marker.action = Marker.ADD
        center_marker.pose.position.x = self.box_x
        center_marker.pose.position.y = self.box_y
        center_marker.pose.position.z = 0.0
        center_marker.pose.orientation.w = 1.0
        center_marker.scale.x = 0.2
        center_marker.scale.y = 0.2
        center_marker.scale.z = 0.2
        center_marker.color.a = 1.0
        center_marker.color.r = 1.0
        center_marker.color.g = 0.5
        center_marker.color.b = 0.0
        arr.markers.append(center_marker)
        
        # 검사 포인트 마커들
        for idx, ps in enumerate(self.inspection_points, start=1):
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = now
            m.ns = "box_inspection"
            m.id = 100 + idx
            m.type = Marker.ARROW
            m.action = Marker.ADD
            m.pose = ps.pose
            m.scale.x = 0.3
            m.scale.y = 0.08
            m.scale.z = 0.08
            m.color.a = 1.0
            m.color.r = 0.2
            m.color.g = 1.0
            m.color.b = 0.2
            arr.markers.append(m)
            
            # 라벨 마커
            t = Marker()
            t.header.frame_id = "map"
            t.header.stamp = now
            t.ns = "box_inspection_text"
            t.id = 200 + idx
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = ps.pose.position.x
            t.pose.position.y = ps.pose.position.y
            t.pose.position.z = 0.3
            t.pose.orientation.w = 1.0
            t.scale.z = 0.15
            t.color.a = 1.0
            t.color.r = 1.0
            t.color.g = 1.0
            t.color.b = 1.0
            t.text = f"P{idx}"
            arr.markers.append(t)
        
        self.node.inspection_marker_pub.publish(arr)
        
        # PoseArray도 발행
        pose_array = PoseArray()
        pose_array.header.frame_id = "map"
        pose_array.header.stamp = now
        for ps in self.inspection_points:
            pose_array.poses.append(ps.pose)
        self.node.inspection_pose_pub.publish(pose_array)
    
    def _start_navigation(self, pose: PoseStamped) -> bool:
        """Nav2 액션 목표 전송"""
        if self.node.nav_client is None:
            self.node.get_logger().error("Nav2 action client not initialized")
            return False
        
        if not self.node.nav_client.wait_for_server(timeout_sec=self.node.nav_server_wait_timeout):
            self.node.get_logger().error(
                f"Nav2 action server '{self.node.navigate_action_name}' not available"
            )
            return False
        
        goal = NavigateToPose.Goal()
        goal.pose = pose
        
        self.nav_status = "sending"
        self.nav_send_time = self.node.get_clock().now().nanoseconds / 1e9
        
        send_future = self.node.nav_client.send_goal_async(goal)
        send_future.add_done_callback(self._on_nav_goal_response)
        return True
    
    def _on_nav_goal_response(self, future) -> None:
        try:
            goal_handle = future.result()
        except Exception as exc:
            self.node.get_logger().error(f"Navigation goal send failed: {exc}")
            self.nav_status = "failed"
            return
        
        if goal_handle is None or not goal_handle.accepted:
            self.node.get_logger().warning("Navigation goal rejected")
            self.nav_status = "rejected"
            return
        
        self.nav_goal_handle = goal_handle
        self.nav_status = "active"
        self.nav_result_future = goal_handle.get_result_async()
        self.nav_result_future.add_done_callback(self._on_nav_result)
    
    def _on_nav_result(self, future) -> None:
        try:
            result = future.result()
        except Exception as exc:
            self.node.get_logger().error(f"Navigation result retrieval failed: {exc}")
            self.nav_status = "failed"
            return
        
        status = getattr(result, "status", None)
        if status == 4:  # SUCCEEDED
            self.nav_status = "succeeded"
        elif status == 2:  # CANCELED
            self.nav_status = "canceled"
        else:
            self.nav_status = "failed"
    
    def _navigation_timed_out(self, now_s: float) -> bool:
        if self.nav_send_time is None:
            return False
        if self.nav_status not in ("sending", "active"):
            return False
        return (now_s - self.nav_send_time) > self.node.navigation_timeout
    
    def _reset_navigation_state(self) -> None:
        if self.nav_goal_handle is not None and self.nav_status in ("sending", "active"):
            try:
                self.nav_goal_handle.cancel_goal_async()
            except Exception:
                pass
        self.nav_status = "idle"
        self.nav_goal_handle = None
        self.nav_result_future = None
        self.nav_send_time = None
    
    def _dispatch_next_nav_point(self) -> None:
        if not self.inspection_points:
            return
        
        # 재귀 대신 반복문으로 실패 시 다음 포인트로 이동
        max_attempts = len(self.inspection_points)
        attempts = 0
        
        while attempts < max_attempts:
            self.current_point_index += 1
            
            if self.current_point_index >= len(self.inspection_points):
                self.node.get_logger().info("✓ Completed all 8-direction inspection waypoints")
                self._reset_navigation_state()
                self.current_point_index = -1
                self.inspection_completed = True  # 완료 플래그 설정
                return
            
            goal_pose = self.inspection_points[self.current_point_index]
            x = goal_pose.pose.position.x
            y = goal_pose.pose.position.y
            self.node.get_logger().info(
                f"Dispatching nav goal P{self.current_point_index + 1}/"
                f"{len(self.inspection_points)}: ({x:.3f}, {y:.3f})"
            )
            
            if self._start_navigation(goal_pose):
                return  # 성공적으로 전송됨
            
            self.node.get_logger().warning("Failed to send nav goal; trying next point")
            attempts += 1
        
        # 모든 포인트 전송 실패
        self.node.get_logger().error("All navigation goals failed to send")
        self._reset_navigation_state()
        self.current_point_index = -1
        self.inspection_completed = True
    
    def _finalize_inspection(self, found_object: bool = False, object_label: str = "") -> Optional[RobotState]:
        """
        8방향 탐색 완료 처리 (중복 호출 방지 포함)
        found_object: cup/bottle 등 발견 여부
        object_label: 발견한 객체 라벨
        """
        # 이미 완료 처리됨 - 중복 방지
        if self.inspection_completed:
            return None
        
        self.inspection_completed = True
        self.node.inspected_box_count += 1
        
        if found_object:
            self.node.get_logger().info(
                f"✅ 8-direction inspection complete (found {object_label}). "
                f"Inspected boxes: {self.node.inspected_box_count}/{self.node.required_box_count}"
            )
        else:
            self.node.get_logger().info(
                f"✅ 8-direction inspection complete. "
                f"Inspected boxes: {self.node.inspected_box_count}/{self.node.required_box_count}"
            )
        
        # 필요한 박스 개수 완료 시 미션 종료
        if self.node.inspected_box_count >= self.node.required_box_count:
            self.node.get_logger().info(
                "🎉 Mission Complete! All boxes inspected. Shutting down..."
            )
            self.node._publish_pause("mission complete")
            raise SystemExit
        
        self.node._publish_resume("inspection complete, resuming exploration")
        return ExploreState(self.node)

    def handle(
        self,
        detections: List[DetectionResult],
        timestamp: float,
    ) -> Optional[RobotState]:
        """
        각 웨이포인트에서 cup/bottle 등 감지 가능.
        모든 웨이포인트 완료 시 ExploreState로 복귀.
        """
        now_s = self.node.get_clock().now().nanoseconds / 1e9
        
        # 이미 완료된 상태면 ExploreState로 복귀
        if self.inspection_completed:
            return self._finalize_inspection()
        
        # 타임아웃 체크
        if self._navigation_timed_out(now_s):
            self.node.get_logger().warning(
                f"Navigation to P{self.current_point_index + 1} timed out; skipping"
            )
            self._reset_navigation_state()
            self._dispatch_next_nav_point()
            
            # 완료 체크 (플래그 기반)
            if self.inspection_completed:
                return self._finalize_inspection()
            return None
        
        # 네비게이션 상태 처리
        if self.nav_status == "succeeded":
            self.node.get_logger().info(
                f"✓ Arrived at P{self.current_point_index + 1}; "
                "scanning for objects..."
            )
            
            # cup/bottle 감지 시 이미지 저장 후 탐색 종료
            for d in detections:
                if d.label in self.targets:
                    self.node.get_logger().info(
                        f"🎯 Detected '{d.label}' at P{self.current_point_index + 1}! Saving image..."
                    )
                    self.node.trigger_save_image(f"P{self.current_point_index + 1}_{d.label}")
                    self.targets.remove(d.label)
                    
                    # 비동기 이미지 저장 - 플래그가 True인 동안 콜백이 처리됨
                    # blocking sleep 대신 상태 전환 후 다음 프레임에서 저장됨
                    self.node.get_logger().info(
                        f"✓ Found {d.label}! Ending 8-direction inspection early."
                    )
                    self._reset_navigation_state()
                    
                    # cup/bottle 발견해도 inspected_box_count 증가
                    return self._finalize_inspection(found_object=True, object_label=d.label)
            
            self._reset_navigation_state()
            self._dispatch_next_nav_point()
            
            # 완료 체크 (플래그 기반)
            if self.inspection_completed:
                return self._finalize_inspection()
            
            return None
        
        if self.nav_status in ("failed", "rejected", "canceled"):
            self.node.get_logger().warning(
                f"Nav to P{self.current_point_index + 1} {self.nav_status}; skipping"
            )
            self._reset_navigation_state()
            self._dispatch_next_nav_point()
            
            # 완료 체크 (플래그 기반)
            if self.inspection_completed:
                return self._finalize_inspection()
            
            return None
        
        # idle이고 완료 플래그가 설정됨
        if self.nav_status == "idle" and self.inspection_completed:
            return self._finalize_inspection()
        
        return None