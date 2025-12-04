# osp_master_node

Utility ROS 2 nodes used to supervise exploration behavior alongside `explore_lite`.

## Box Monitor Node

The `box_monitor` node runs an Ultralytics YOLO model directly on the RGB stream coming from the OAK-D camera, visualizes the detections, and commands `explore_lite` to pause once a `box` label has been seen for a configurable number of consecutive frames.

### Subscriptions

| Topic | Type | Description |
| --- | --- | --- |
| `/oakd/rgb/preview/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | RGB stream used for visualization and inference. |

### Publications

| Topic | Type | Description |
| --- | --- | --- |
| `explore/resume` | `std_msgs/msg/Bool` | Sends `False` to pause `explore_lite` once the target label is confirmed. |

### Parameters

| Name | Default | Description |
| --- | --- | --- |
| `image_topic` | `/oakd/rgb/preview/image_raw/compressed` | Source topic for the compressed RGB stream. |
| `resume_topic` | `explore/resume` | Target topic to command `explore_lite`. |
| `target_label` | `box` | Class name that should stop the robot. |
| `consecutive_frames` | `3` | Number of consecutive frames that must contain the `target_label` before pausing exploration. |
| `model_path` | `yolov8m.pt` | Path to the Ultralytics model weights. |
| `confidence_threshold` | `0.3` | Minimum detection confidence to keep. |
| `imgsz` | `640` | Image size forwarded to Ultralytics during inference. |
| `device` | `cuda:0` | Device identifier understood by Ultralytics (e.g., `cuda:0`, `cpu`). The node automatically falls back to CPU if CUDA isn't available. |
| `show_window` | `True` | Whether to pop up an OpenCV window that streams the annotated frames. Set to `False` for headless deployments. |
| `window_name` | `YOLO Detections` | Name of the OpenCV window. |
| `window_width` | `960` | Desired window width in pixels. Frames are scaled and center-cropped to fill the window without black bars. |
| `window_height` | `720` | Desired window height in pixels. Frames are scaled and center-cropped to fill the window without black bars. |
| `resume_timeout_sec` | `10.0` | Time (seconds) without seeing the target label before automatically resuming exploration. |
| `manage_stack` | `True` | Whether the node should launch SLAM, Nav2, and `explore_lite` automatically. |
| `setup_script_path` | `` | Optional path to a setup script (e.g., `~/ros2_ws/install/setup.bash`) sourced before running launch commands. Leave empty to use the current environment. |
| `slam_launch_cmd` | `ros2 launch turtlebot4_navigation slam.launch.py` | Command used to start the SLAM stack. |
| `slam_wait_topic` | `/map` | Topic whose availability indicates the SLAM stack is ready. |
| `slam_wait_timeout` | `60.0` | Seconds to wait for the SLAM readiness topic. |
| `nav2_launch_cmd` | `ros2 launch turtlebot4_navigation nav2.launch.py` | Command used to start Nav2. |
| `nav2_wait_topic` | `/navigate_to_pose/_action/status` | Topic whose availability indicates Nav2 is ready. |
| `nav2_wait_timeout` | `60.0` | Seconds to wait for the Nav2 readiness topic. |
| `explore_launch_cmd` | `ros2 launch explore_lite explore.launch.py` | Command used to start `explore_lite`. |
| `explore_wait_topic` | `/explore/status` | Topic whose availability indicates `explore_lite` is ready. |
| `explore_wait_timeout` | `60.0` | Seconds to wait for the `explore_lite` readiness topic. |
| `launch_poll_period` | `0.5` | Polling interval (seconds) when checking for readiness topics. |

### Running the node

```bash
source install/setup.bash
ros2 run osp_master_node box_monitor
```

You can override parameters directly from the command line, e.g.

```bash
ros2 run osp_master_node box_monitor --ros-args -p target_label:=box -p consecutive_frames:=3 -p show_window:=True
```

Alternatively, launch the node with declarative arguments:

```bash
ros2 launch osp_master_node box_monitor.launch.py show_window:=False consecutive_frames:=4
```

### Notes

- The OpenCV window automatically highlights the target label in red while other detections remain green.
- Install [`ultralytics`](https://pypi.org/project/ultralytics/) (and GPU acceleration libraries if desired) in the same environment before running the node.
- Display frames maintain the original aspect ratio; the window zooms/crops slightly so it always fills the requested size without adding black borders.
- Once the `target_label` has been seen for the configured number of frames the node publishes `False` on `explore/resume` continuously, keeping the robot paused. When the label disappears for `resume_timeout_sec` seconds it publishes `True` to restart `explore_lite`.
- With `manage_stack:=True` the node launches SLAM → Nav2 → `explore_lite` in sequence, waiting for each readiness topic before continuing and automatically issuing an initial `True` command on `explore/resume`.
- If you are running on a headless machine, disable the window with `show_window:=False` to avoid OpenCV errors.
