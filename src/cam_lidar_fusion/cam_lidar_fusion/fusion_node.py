import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import message_filters
from sensor_msgs.msg import CameraInfo, CompressedImage
from geometry_msgs.msg import PointStamped
from visualization_msgs.msg import Marker
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_point
import image_geometry
import numpy as np
import cv2
from cv_bridge import CvBridge


from obstacle_detector.msg import Obstacles, CircleObstacle
from yolo_msgs.msg import DetectionArray

class FusionNode(Node):
    def __init__(self):
        super().__init__('fusion_node')

        self.cv_bridge = CvBridge()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.camera_model = image_geometry.PinholeCameraModel()
        self.create_subscription(
            CameraInfo,
            '/oakd/rgb/preview/camera_info',
            self.camera_info_callback,
            10
        )
        self.camera_info_received = False

        self.create_subscription(
            CompressedImage,
            '/oakd/rgb/preview/image_raw/compressed',
            self.image_callback,
            qos_profile_sensor_data
        )
        # -------------------------------------

        self.lidar_sub = message_filters.Subscriber(
            self, Obstacles, '/raw_obstacles', qos_profile=qos_profile_sensor_data)
        
        self.yolo_sub = message_filters.Subscriber(
            self, DetectionArray, '/yolo/detections', qos_profile=qos_profile_sensor_data)
        
        # --- DEBUG: 개별 토픽 수신 확인용 ---
        self.create_subscription(Obstacles, '/raw_obstacles', self.debug_lidar_callback, qos_profile_sensor_data)
        self.create_subscription(DetectionArray, '/yolo/detections', self.debug_yolo_callback, qos_profile_sensor_data)
        # ----------------------------------

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.lidar_sub, self.yolo_sub], queue_size=10, slop=0.2)
        self.ts.registerCallback(self.fusion_callback)

        self.box_pub = self.create_publisher(Obstacles, '/box_world_pose', 10)
        self.marker_pub = self.create_publisher(Marker, '/box_marker', 10)

        self.get_logger().info("Fusion Node Started. Waiting for data...")

    def image_callback(self, msg):
        try:
            cv_image = self.cv_bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
            h, w = cv_image.shape[:2]
            # self.get_logger().info(f"DEBUG: Actual Image Resolution: {w}x{h}")
            
        except Exception as e:
            self.get_logger().warn(f"Image decode error: {e}")

    def debug_lidar_callback(self, msg):
        # self.get_logger().info(f"DEBUG: LiDAR msg received. Stamp: {msg.header.stamp.sec}.{msg.header.stamp.nanosec}")
        pass

    def debug_yolo_callback(self, msg):
        # self.get_logger().info(f"DEBUG: YOLO msg received. Stamp: {msg.header.stamp.sec}.{msg.header.stamp.nanosec}")
        pass

    def camera_info_callback(self, msg):
        if not self.camera_info_received:
            self.camera_model.fromCameraInfo(msg)
            self.camera_info_received = True
            self.get_logger().info(f"Camera Info Received. Frame: {msg.header.frame_id}")

    def fusion_callback(self, lidar_msg, yolo_msg):
        if not self.camera_info_received:
            self.get_logger().warn("Fusion callback called but Camera Info not yet received.")
            return

        target_frame = self.camera_model.tfFrame() 
        source_frame = lidar_msg.header.frame_id 

        # 이번 콜백에서 매칭된 박스들을 임시로 저장
        matched_boxes = []  # [(map_x, map_y, map_z, radius, distance_from_robot)]

        try:
            transform = self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                rclpy.time.Time())
            
            # 로봇 현재 위치 가져오기 (map 기준)
            try:
                robot_transform = self.tf_buffer.lookup_transform(
                    'map',
                    source_frame,
                    rclpy.time.Time())
                robot_x = robot_transform.transform.translation.x
                robot_y = robot_transform.transform.translation.y
            except Exception as e:
                self.get_logger().warn(f"Could not get robot position: {e}")
                robot_x, robot_y = 0.0, 0.0
            
            for circle in lidar_msg.circles:
                lidar_point = PointStamped()
                lidar_point.header.frame_id = source_frame
                lidar_point.header.stamp = lidar_msg.header.stamp
                lidar_point.point.x = circle.center.x
                lidar_point.point.y = circle.center.y
                lidar_point.point.z = 0.0

                try:
                    cam_point = do_transform_point(lidar_point, transform)
                except Exception as e:
                    self.get_logger().warn(f"TF Transform Fail: {e}")
                    continue

                # 카메라 뒤쪽에 있는 점은 무시 (Z < 0)
                if cam_point.point.z <= 0:
                    continue

                u, v = self.camera_model.project3dToPixel(
                    (cam_point.point.x, cam_point.point.y, cam_point.point.z)
                )

                if self.check_overlap(u, v, yolo_msg, circle, cam_point):
                    try:
                        transform_map = self.tf_buffer.lookup_transform(
                            'map',
                            source_frame,
                            rclpy.time.Time())
                        
                        map_point = do_transform_point(lidar_point, transform_map)
                        
                        bx, by = map_point.point.x, map_point.point.y
                        bz = map_point.point.z
                        br = circle.radius
                        
                        # 로봇과의 거리 계산
                        distance = np.sqrt((bx - robot_x)**2 + (by - robot_y)**2)
                        matched_boxes.append((bx, by, bz, br, distance))
                        
                    except Exception as e:
                        self.get_logger().warn(f"Could not transform to map frame: {e}")

            if matched_boxes:
                matched_boxes.sort(key=lambda x: x[4])  # distance로 정렬
                closest = matched_boxes[0]
                px, py, pz, pr, dist = closest
                
                self.get_logger().info(
                    f"Publishing closest box: ({px:.2f}, {py:.2f}), "
                    f"distance: {dist:.2f}m, total matched: {len(matched_boxes)}"
                )
                
                box_msg = CircleObstacle()
                box_msg.center.x = px
                box_msg.center.y = py
                box_msg.center.z = pz
                box_msg.radius = pr
                
                # Obstacles 발행 (가장 가까운 박스 하나만 포함)
                obstacles_msg = Obstacles()
                obstacles_msg.header.frame_id = "map"
                obstacles_msg.header.stamp = self.get_clock().now().to_msg()
                obstacles_msg.circles.append(box_msg)
                self.box_pub.publish(obstacles_msg)

                # Marker 발행 (가장 가까운 박스)
                marker = Marker()
                marker.header.frame_id = "map"
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = "closest_box"
                marker.id = 0
                marker.type = Marker.CYLINDER
                marker.action = Marker.ADD
                marker.pose.position.x = px
                marker.pose.position.y = py
                marker.pose.position.z = pz
                marker.pose.orientation.w = 1.0
                marker.scale.x = pr * 2.0
                marker.scale.y = pr * 2.0
                marker.scale.z = 0.5 
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0
                marker.color.a = 0.8
                marker.lifetime.sec = 1
                self.marker_pub.publish(marker)

        except Exception as e:
            self.get_logger().warn(f"Fusion Process Error: {e}")

    def check_overlap(self, u, v, yolo_msg, circle_data, cam_point):
        # 이미지 해상도 내에 있는지 1차 확인
        img_w = self.camera_model.width
        img_h = self.camera_model.height
        
        if not (0 <= u < img_w and 0 <= v < img_h):
            self.get_logger().debug(f"Projected point ({u}, {v}) is out of image bounds ({img_w}x{img_h})")
            return # 이미지 범위를 벗어남


        for detection in yolo_msg.detections:
            # "box" 클래스인지 확인
            if detection.class_name == "box":
                bbox = detection.bbox
                
                # BoundingBox2D 타입 처리
                cx = bbox.center.position.x
                cy = bbox.center.position.y
                w = bbox.size.x
                h = bbox.size.y

                # 좌상단(min), 우하단(max) 계산
                x_min = cx - (w / 2.0)
                x_max = cx + (w / 2.0)
                y_min = cy - (h / 2.0)
                y_max = cy + (h / 2.0)
                
                # self.get_logger().info(
                #     f"  - Box: x=[{int(x_min)}~{int(x_max)}], y=[{int(y_min)}~{int(y_max)}]"
                # )

                if x_min <= u <= x_max and y_min <= v <= y_max:
                    self.get_logger().info(
                        f"\n[MATCH FOUND!]\n"
                        f" - Class: {detection.class_name} (ID: {detection.id})\n"
                        f" - LiDAR Pos: ({circle_data.center.x:.2f}, {circle_data.center.y:.2f})\n"
                        f" - Projected Pixel: ({int(u)}, {int(v)})\n"
                        f" - BBox X range: {int(x_min)} ~ {int(x_max)}"
                    )
                    
                    # TODO: 여기서 매칭된 객체에 대한 결과 처리 
                    # (예: 새로운 커스텀 메시지 발행 or Navigation 목표점 설정)
                    return True # 하나의 LiDAR 점은 하나의 박스에만 매칭된다고 가정
        
        return False

def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()