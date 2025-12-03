"""ROS 2 node to visualize YOLO detections and control explore_lite."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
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
            "resume_topic", "explore/resume"
        ).value
        self.target_label = self.declare_parameter("target_label", "box").value
        self.model_path = self.declare_parameter("model_path", "yolov8m.pt").value
        requested_device = self.declare_parameter("device", "cuda:0").value
        self.device = self._select_device(requested_device)
        self.confidence_threshold = float(
            self.declare_parameter("confidence_threshold", 0.3).value
        )
        self.imgsz = int(self.declare_parameter("imgsz", 640).value)
        self.window_width = int(self.declare_parameter("window_width", 960).value)
        self.window_height = int(self.declare_parameter("window_height", 720).value)
        self.consecutive_threshold = int(
            self.declare_parameter("consecutive_frames", 3).value
        )
        self.show_window = bool(self.declare_parameter("show_window", True).value)
        self.window_name = self.declare_parameter(
            "window_name", "YOLO Detections"
        ).value

        self.consecutive_box_frames = 0
        self.explore_paused = False
        self.last_box_seen_time: Optional[float] = None
        self.resume_timeout = float(self.declare_parameter("resume_timeout_sec", 10.0).value)
        self.model = self._load_model()

        self.image_sub = self.create_subscription(
            CompressedImage,
            self.image_topic,
            self._on_image,
            10,
        )
        self.resume_pub = self.create_publisher(Bool, self.resume_topic, 10)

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
            f"threshold={self.consecutive_threshold} frames, model={self.model_path}",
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

    def _on_image(self, msg: CompressedImage) -> None:
        frame = self._decode_image(msg)
        if frame is None:
            return

        detections = self._run_inference(frame)
        if detections:
            self._draw_detections(frame, detections)
            self._update_detection_state(detections)
        else:
            self._reset_detection_state()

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

                # update last seen time for target label tracking
                if label == self.target_label:
                    self.last_box_seen_time = self.get_clock().now().nanoseconds / 1e9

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

    def _update_detection_state(self, detections: List[DetectionResult]) -> None:
        # count consecutive frames that contain the target label
        if any(det.label == self.target_label for det in detections):
            self.consecutive_box_frames += 1
        else:
            self.consecutive_box_frames = 0

        # If the target has been seen for enough consecutive frames, always publish the pause
        if self.consecutive_box_frames >= self.consecutive_threshold:
            self._publish_pause()

        # If we're currently paused and haven't seen the box for longer than the timeout, resume
        if self.explore_paused and self.last_box_seen_time is not None:
            age = self.get_clock().now().nanoseconds / 1e9 - self.last_box_seen_time
            if age > self.resume_timeout:
                self._publish_resume()

    def _reset_detection_state(self) -> None:
        self.consecutive_box_frames = 0

    def _publish_resume(self) -> None:
        msg = Bool()
        msg.data = True
        self.resume_pub.publish(msg)
        self.explore_paused = False
        self.get_logger().info(f"Resumed explore_lite after {self.resume_timeout}s without '{self.target_label}'")

    def _publish_pause(self) -> None:
        msg = Bool()
        msg.data = False
        self.resume_pub.publish(msg)
        self.explore_paused = True
        self.get_logger().info(
            f"Paused explore_lite after detecting '{self.target_label}' for {self.consecutive_box_frames} frames"
        )

    def destroy_node(self) -> bool:
        if self.show_window:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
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
