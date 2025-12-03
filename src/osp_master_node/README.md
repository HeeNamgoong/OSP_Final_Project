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
| `window_width` | `960` | Desired window width in pixels. Frames are letterboxed to fit while preserving aspect ratio. |
| `window_height` | `720` | Desired window height in pixels. Frames are letterboxed to fit while preserving aspect ratio. |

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
- Display frames maintain the original aspect ratio; the window will letterbox/pillarbox as needed instead of stretching the image.
- Once the `target_label` has been seen for the configured number of frames the node emits `False` on `explore/resume`. The message is only sent once per run; restarting the node or manually resuming exploration re-arms the trigger.
- If you are running on a headless machine, disable the window with `show_window:=False` to avoid OpenCV errors.
