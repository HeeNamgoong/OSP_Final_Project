"""Launch file for the box_monitor node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    image_topic = LaunchConfiguration("image_topic")
    resume_topic = LaunchConfiguration("resume_topic")
    target_label = LaunchConfiguration("target_label")
    consecutive_frames = LaunchConfiguration("consecutive_frames")
    model_path = LaunchConfiguration("model_path")
    confidence_threshold = LaunchConfiguration("confidence_threshold")
    imgsz = LaunchConfiguration("imgsz")
    device = LaunchConfiguration("device")
    show_window = LaunchConfiguration("show_window")
    window_name = LaunchConfiguration("window_name")
    window_width = LaunchConfiguration("window_width")
    window_height = LaunchConfiguration("window_height")
    resume_timeout = LaunchConfiguration("resume_timeout_sec")
    use_sim_time = LaunchConfiguration("use_sim_time")
    manage_stack = LaunchConfiguration("manage_stack")
    setup_script_path = LaunchConfiguration("setup_script_path")
    slam_launch_cmd = LaunchConfiguration("slam_launch_cmd")
    slam_wait_topic = LaunchConfiguration("slam_wait_topic")
    slam_wait_timeout = LaunchConfiguration("slam_wait_timeout")
    nav2_launch_cmd = LaunchConfiguration("nav2_launch_cmd")
    nav2_wait_topic = LaunchConfiguration("nav2_wait_topic")
    nav2_wait_timeout = LaunchConfiguration("nav2_wait_timeout")
    explore_launch_cmd = LaunchConfiguration("explore_launch_cmd")
    explore_wait_topic = LaunchConfiguration("explore_wait_topic")
    explore_wait_timeout = LaunchConfiguration("explore_wait_timeout")
    launch_poll_period = LaunchConfiguration("launch_poll_period")

    declare_arguments = [
        DeclareLaunchArgument(
            "image_topic",
            default_value="/oakd/rgb/preview/image_raw/compressed",
            description="Compressed RGB image topic to visualize",
        ),
        DeclareLaunchArgument(
            "resume_topic",
            default_value="explore/resume",
            description="Topic used to pause explore_lite",
        ),
        DeclareLaunchArgument(
            "target_label",
            default_value="box",
            description="Detection label that should pause exploration",
        ),
        DeclareLaunchArgument(
            "consecutive_frames",
            default_value="3",
            description="Number of consecutive frames needed before pausing",
        ),
        DeclareLaunchArgument(
            "model_path",
            default_value="yolov8m.pt",
            description="Path to the Ultralytics model file",
        ),
        DeclareLaunchArgument(
            "confidence_threshold",
            default_value="0.3",
            description="Minimum detection confidence to keep",
        ),
        DeclareLaunchArgument(
            "imgsz",
            default_value="640",
            description="Inference image size passed to Ultralytics",
        ),
        DeclareLaunchArgument(
            "device",
            default_value="cuda:0",
            description="Device identifier (cuda:0, cpu, etc.)",
        ),
        DeclareLaunchArgument(
            "show_window",
            default_value="True",
            description="Whether to display the annotated OpenCV window",
        ),
        DeclareLaunchArgument(
            "window_name",
            default_value="YOLO Detections",
            description="Name of the visualization window",
        ),
        DeclareLaunchArgument(
            "window_width",
            default_value="960",
            description="Width of the OpenCV window",
        ),
        DeclareLaunchArgument(
            "window_height",
            default_value="720",
            description="Height of the OpenCV window",
        ),
        DeclareLaunchArgument(
            "resume_timeout_sec",
            default_value="10.0",
            description="Seconds without detection before resuming exploration",
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="False",
            description="Use simulation time if available",
        ),
        DeclareLaunchArgument(
            "manage_stack",
            default_value="True",
            description="Whether to orchestrate SLAM/Nav2/Explore launches automatically",
        ),
        DeclareLaunchArgument(
            "setup_script_path",
            default_value="",
            description="Optional setup script to source before running launch commands",
        ),
        DeclareLaunchArgument(
            "slam_launch_cmd",
            default_value="ros2 launch turtlebot4_navigation slam.launch.py",
            description="Command used to launch the SLAM stack",
        ),
        DeclareLaunchArgument(
            "slam_wait_topic",
            default_value="/map",
            description="Topic that indicates the SLAM stack is ready",
        ),
        DeclareLaunchArgument(
            "slam_wait_timeout",
            default_value="60.0",
            description="Seconds to wait for the SLAM topic",
        ),
        DeclareLaunchArgument(
            "nav2_launch_cmd",
            default_value="ros2 launch turtlebot4_navigation nav2.launch.py",
            description="Command used to launch Nav2",
        ),
        DeclareLaunchArgument(
            "nav2_wait_topic",
            default_value="/navigate_to_pose/_action/status",
            description="Topic that indicates Nav2 is ready",
        ),
        DeclareLaunchArgument(
            "nav2_wait_timeout",
            default_value="60.0",
            description="Seconds to wait for the Nav2 topic",
        ),
        DeclareLaunchArgument(
            "explore_launch_cmd",
            default_value="ros2 launch explore_lite explore.launch.py",
            description="Command used to launch explore_lite",
        ),
        DeclareLaunchArgument(
            "explore_wait_topic",
            default_value="/explore/status",
            description="Topic that indicates explore_lite is ready",
        ),
        DeclareLaunchArgument(
            "explore_wait_timeout",
            default_value="60.0",
            description="Seconds to wait for the explore_lite topic",
        ),
        DeclareLaunchArgument(
            "launch_poll_period",
            default_value="0.5",
            description="Polling interval (s) when waiting for topics",
        ),
    ]

    node = Node(
        package="osp_master_node",
        executable="box_monitor",
        name="box_monitor",
        output="screen",
        parameters=[
            {
                "image_topic": image_topic,
                "resume_topic": resume_topic,
                "target_label": target_label,
                "consecutive_frames": ParameterValue(
                    consecutive_frames,
                    value_type=int,
                ),
                "model_path": model_path,
                "confidence_threshold": ParameterValue(
                    confidence_threshold,
                    value_type=float,
                ),
                "imgsz": ParameterValue(
                    imgsz,
                    value_type=int,
                ),
                "device": device,
                "show_window": ParameterValue(
                    show_window,
                    value_type=bool,
                ),
                "window_name": window_name,
                "window_width": ParameterValue(
                    window_width,
                    value_type=int,
                ),
                "window_height": ParameterValue(
                    window_height,
                    value_type=int,
                ),
                "resume_timeout_sec": ParameterValue(
                    resume_timeout,
                    value_type=float,
                ),
                "use_sim_time": ParameterValue(
                    use_sim_time,
                    value_type=bool,
                ),
                "manage_stack": ParameterValue(
                    manage_stack,
                    value_type=bool,
                ),
                "setup_script_path": setup_script_path,
                "slam_launch_cmd": slam_launch_cmd,
                "slam_wait_topic": slam_wait_topic,
                "slam_wait_timeout": ParameterValue(
                    slam_wait_timeout,
                    value_type=float,
                ),
                "nav2_launch_cmd": nav2_launch_cmd,
                "nav2_wait_topic": nav2_wait_topic,
                "nav2_wait_timeout": ParameterValue(
                    nav2_wait_timeout,
                    value_type=float,
                ),
                "explore_launch_cmd": explore_launch_cmd,
                "explore_wait_topic": explore_wait_topic,
                "explore_wait_timeout": ParameterValue(
                    explore_wait_timeout,
                    value_type=float,
                ),
                "launch_poll_period": ParameterValue(
                    launch_poll_period,
                    value_type=float,
                ),
            }
        ],
    )

    return LaunchDescription(declare_arguments + [node])
