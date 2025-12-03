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
    use_sim_time = LaunchConfiguration("use_sim_time")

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
                "use_sim_time": ParameterValue(
                    use_sim_time,
                    value_type=bool,
                ),
            }
        ],
    )

    return LaunchDescription(declare_arguments + [node])
