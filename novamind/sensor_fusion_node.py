#!/usr/bin/env python3
"""Sensor Fusion Node for NovaMind.

This node fuses camera imagery with LiDAR scans to produce a rich
scene context. It runs YOLOv8 object detection on camera frames,
maps detected objects to LiDAR ranges for distance estimation, and
publishes a structured JSON scene context.
"""

import json
import math
import time
from typing import Any, Dict, List, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import String


class SensorFusionNode(Node):
    """ROS 2 node that fuses camera and LiDAR data for object detection.

    Subscribes to camera images, LiDAR scans, and odometry. Runs YOLOv8
    inference on camera frames (rate-limited by frame_skip), estimates
    object distances using LiDAR data, and publishes scene context JSON.

    Attributes:
        model: The loaded YOLO model instance.
        latest_scan: Most recently received LaserScan message.
        latest_odom: Most recently received Odometry message.
        frame_count: Counter used for frame skipping.
    """

    def __init__(self) -> None:
        """Initialize the SensorFusionNode with parameters, model, and ROS interfaces."""
        super().__init__('sensor_fusion')

        # Declare parameters
        self.declare_parameter('yolo_model', 'yolov8n.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('frame_skip', 5)
        self.declare_parameter('lidar_fov_degrees', 360.0)
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('camera_hfov', 60.0)

        # Read parameters
        self._yolo_model_path: str = self.get_parameter('yolo_model').value
        self._confidence_threshold: float = self.get_parameter('confidence_threshold').value
        self._frame_skip: int = self.get_parameter('frame_skip').value
        self._lidar_fov_degrees: float = self.get_parameter('lidar_fov_degrees').value
        self._image_width: int = self.get_parameter('image_width').value
        self._image_height: int = self.get_parameter('image_height').value
        self._camera_hfov: float = self.get_parameter('camera_hfov').value

        # State variables
        self._latest_scan: Optional[LaserScan] = None
        self._latest_odom: Optional[Odometry] = None
        self._frame_count: int = 0

        # Load YOLO model
        self._model = None
        try:
            from ultralytics import YOLO
            self.get_logger().info(
                f'Loading YOLO model: {self._yolo_model_path}'
            )
            self._model = YOLO(self._yolo_model_path)
            self.get_logger().info('YOLO model loaded successfully.')
        except ImportError:
            self.get_logger().error(
                'ultralytics package not installed. '
                'Install with: pip install ultralytics'
            )
        except Exception as e:
            self.get_logger().error(
                f'Failed to load YOLO model "{self._yolo_model_path}": {e}. '
                f'The model may need to be downloaded on first run.'
            )

        # Publisher
        self._scene_pub = self.create_publisher(String, '/scene_context', 10)

        # Subscribers
        self._image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self._image_callback,
            10,
        )
        self._scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self._scan_callback,
            10,
        )
        self._odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self._odom_callback,
            10,
        )

        self.get_logger().info('SensorFusionNode initialized and ready.')

    def _image_callback(self, msg: Image) -> None:
        """Process incoming camera images with frame skipping.

        Increments the frame counter and only processes every Nth frame
        (controlled by the frame_skip parameter) to limit CPU usage.
        When processing, converts the image to a numpy array, runs
        object detection, estimates distances, and publishes scene context.

        Args:
            msg: ROS Image message from the camera.
        """
        self._frame_count += 1
        if self._frame_count % self._frame_skip != 0:
            return

        if self._model is None:
            self.get_logger().warn(
                'YOLO model not loaded. Skipping frame processing.',
                throttle_duration_sec=10.0,
            )
            return

        # Convert ROS Image to numpy array
        image: np.ndarray = self._ros_image_to_numpy(msg)
        if image is None:
            return

        # Run object detection
        detections: List[Dict[str, Any]] = self._detect_objects(image)

        # Estimate distances using LiDAR data
        if self._latest_scan is not None:
            for detection in detections:
                distance: float = self._estimate_distance(
                    detection['bbox'], self._latest_scan
                )
                detection['distance_m'] = round(distance, 2)

                # Calculate bearing from bounding box center
                bbox = detection['bbox']
                center_x: int = int((bbox['x1'] + bbox['x2']) / 2)
                bearing: float = self._pixel_to_angle(
                    center_x, self._image_width, self._camera_hfov
                )
                detection['bearing_deg'] = round(bearing, 1)
        else:
            self.get_logger().debug(
                'No LiDAR scan available. Distances not estimated.'
            )
            for detection in detections:
                detection['distance_m'] = -1.0
                bbox = detection['bbox']
                center_x = int((bbox['x1'] + bbox['x2']) / 2)
                detection['bearing_deg'] = round(
                    self._pixel_to_angle(
                        center_x, self._image_width, self._camera_hfov
                    ),
                    1,
                )

        # Build and publish scene context
        scene_json: str = self._build_scene_context(detections)
        scene_msg = String()
        scene_msg.data = scene_json
        self._scene_pub.publish(scene_msg)

        self.get_logger().debug(
            f'Published scene context with {len(detections)} detection(s).'
        )

    def _scan_callback(self, msg: LaserScan) -> None:
        """Cache the latest LiDAR scan message.

        Stores the most recent LaserScan for use in distance estimation
        when a camera frame is processed.

        Args:
            msg: ROS LaserScan message from the LiDAR sensor.
        """
        self._latest_scan = msg

    def _odom_callback(self, msg: Odometry) -> None:
        """Cache the latest odometry message.

        Stores the most recent Odometry for potential use in coordinate
        transformations and scene context enrichment.

        Args:
            msg: ROS Odometry message from the robot's odometry source.
        """
        self._latest_odom = msg

    def _ros_image_to_numpy(self, msg: Image) -> Optional[np.ndarray]:
        """Convert a ROS Image message to a numpy ndarray.

        Supports common ROS image encodings including rgb8, bgr8, rgba8,
        bgra8, and mono8. Falls back to attempting a raw conversion for
        other encodings.

        Args:
            msg: ROS Image message to convert.

        Returns:
            Numpy array of shape (H, W, C) or (H, W) for mono images,
            or None if conversion fails.
        """
        try:
            encoding: str = msg.encoding.lower()
            dtype = np.uint8

            if encoding in ('rgb8', 'bgr8'):
                channels = 3
            elif encoding in ('rgba8', 'bgra8'):
                channels = 4
            elif encoding in ('mono8', '8uc1'):
                channels = 1
            elif encoding in ('16uc1', 'mono16'):
                dtype = np.uint16
                channels = 1
            else:
                # Attempt generic 3-channel conversion
                channels = 3
                self.get_logger().debug(
                    f'Unknown encoding "{msg.encoding}", '
                    f'attempting 3-channel conversion.'
                )

            image = np.frombuffer(msg.data, dtype=dtype)

            if channels == 1:
                image = image.reshape((msg.height, msg.width))
            else:
                image = image.reshape((msg.height, msg.width, channels))

            # Convert BGR to RGB for YOLO (which expects RGB)
            if encoding == 'bgr8':
                image = image[:, :, ::-1].copy()
            elif encoding == 'bgra8':
                image = image[:, :, [2, 1, 0]].copy()
            elif encoding == 'rgba8':
                image = image[:, :, :3].copy()

            return image

        except Exception as e:
            self.get_logger().error(f'Failed to convert ROS Image to numpy: {e}')
            return None

    def _detect_objects(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Run YOLOv8 inference on an image and return detections.

        Filters detections by the configured confidence threshold and
        extracts class name, confidence, and bounding box coordinates.

        Args:
            image: Numpy array of shape (H, W, C) in RGB format.

        Returns:
            List of detection dicts, each containing:
                - class_name (str): Detected object class name.
                - confidence (float): Detection confidence score.
                - bbox (dict): Bounding box with keys x1, y1, x2, y2.
        """
        detections: List[Dict[str, Any]] = []

        try:
            results = self._model(image, verbose=False)

            if not results or len(results) == 0:
                return detections

            result = results[0]

            if result.boxes is None or len(result.boxes) == 0:
                return detections

            boxes = result.boxes
            for i in range(len(boxes)):
                confidence: float = float(boxes.conf[i])
                if confidence < self._confidence_threshold:
                    continue

                class_id: int = int(boxes.cls[i])
                class_name: str = result.names.get(class_id, f'class_{class_id}')

                # Bounding box in xyxy format (x1, y1, x2, y2)
                xyxy = boxes.xyxy[i].cpu().numpy()
                bbox: Dict[str, float] = {
                    'x1': float(xyxy[0]),
                    'y1': float(xyxy[1]),
                    'x2': float(xyxy[2]),
                    'y2': float(xyxy[3]),
                }

                detections.append({
                    'class_name': class_name,
                    'confidence': round(confidence, 3),
                    'bbox': bbox,
                })

        except Exception as e:
            self.get_logger().error(f'YOLO inference failed: {e}')

        return detections

    def _estimate_distance(
        self, bbox: Dict[str, float], scan: LaserScan
    ) -> float:
        """Estimate distance to a detected object using LiDAR data.

        Maps the horizontal extent of the bounding box to an angular range
        in the LiDAR scan, then returns the minimum range value in that arc
        as the estimated distance to the object.

        Args:
            bbox: Bounding box dict with keys x1, y1, x2, y2 (pixel coords).
            scan: The latest LaserScan message.

        Returns:
            Estimated distance in meters. Returns float('inf') if no valid
            LiDAR reading is available in the angular arc.
        """
        # Calculate angles for left and right edges of the bounding box
        angle_left: float = self._pixel_to_angle(
            int(bbox['x1']), self._image_width, self._camera_hfov
        )
        angle_right: float = self._pixel_to_angle(
            int(bbox['x2']), self._image_width, self._camera_hfov
        )

        # Convert degrees to radians
        angle_left_rad: float = math.radians(angle_left)
        angle_right_rad: float = math.radians(angle_right)

        # Ensure angle_left_rad <= angle_right_rad
        min_angle_rad: float = min(angle_left_rad, angle_right_rad)
        max_angle_rad: float = max(angle_left_rad, angle_right_rad)

        # Map angles to LiDAR scan indices
        ranges: np.ndarray = np.array(scan.ranges, dtype=np.float32)
        num_readings: int = len(ranges)

        if num_readings == 0:
            return float('inf')

        angle_min: float = scan.angle_min
        angle_increment: float = scan.angle_increment

        if angle_increment == 0.0:
            return float('inf')

        # Calculate index range in the scan array
        idx_start: int = max(
            0, int((min_angle_rad - angle_min) / angle_increment)
        )
        idx_end: int = min(
            num_readings - 1,
            int((max_angle_rad - angle_min) / angle_increment),
        )

        if idx_start > idx_end:
            idx_start, idx_end = idx_end, idx_start

        # Clamp indices
        idx_start = max(0, min(idx_start, num_readings - 1))
        idx_end = max(0, min(idx_end, num_readings - 1))

        # Extract the relevant slice and filter valid readings
        arc_ranges: np.ndarray = ranges[idx_start:idx_end + 1]

        # Filter out inf, nan, and zero values
        valid_mask: np.ndarray = np.isfinite(arc_ranges) & (arc_ranges > scan.range_min)
        valid_ranges: np.ndarray = arc_ranges[valid_mask]

        if valid_ranges.size == 0:
            return float('inf')

        min_distance: float = float(np.min(valid_ranges))
        return min_distance

    def _pixel_to_angle(
        self, pixel_x: int, image_width: int, hfov: float
    ) -> float:
        """Convert a horizontal pixel coordinate to a bearing angle.

        Maps a pixel's horizontal position to an angle relative to the
        camera's center. Positive angles are to the right, negative to
        the left.

        Args:
            pixel_x: Horizontal pixel coordinate (0 = left edge).
            image_width: Total image width in pixels.
            hfov: Horizontal field of view of the camera in degrees.

        Returns:
            Bearing angle in degrees. 0 = straight ahead, positive = right,
            negative = left.
        """
        if image_width <= 0:
            return 0.0

        # Normalize pixel position to [-0.5, 0.5]
        normalized: float = (pixel_x / image_width) - 0.5
        # Scale by horizontal field of view
        angle_deg: float = normalized * hfov
        return angle_deg

    def _build_scene_context(self, detections: List[Dict[str, Any]]) -> str:
        """Build a JSON scene context string from detections.

        Constructs a structured JSON representation of the current scene,
        including all detected objects with their class, confidence,
        distance, and bearing. Includes a timestamp and frame ID.

        Args:
            detections: List of detection dicts, each containing class_name,
                       confidence, distance_m, bearing_deg, and bbox.

        Returns:
            JSON string representing the complete scene context.
        """
        objects: List[Dict[str, Any]] = []
        for det in detections:
            obj: Dict[str, Any] = {
                'class_name': det['class_name'],
                'confidence': det['confidence'],
                'distance_m': det.get('distance_m', -1.0),
                'bearing_deg': det.get('bearing_deg', 0.0),
            }
            objects.append(obj)

        # Build odometry frame_id if available
        frame_id: str = 'unknown'
        if self._latest_odom is not None:
            frame_id = self._latest_odom.header.frame_id

        scene_context: Dict[str, Any] = {
            'objects': objects,
            'timestamp': time.time(),
            'frame_id': frame_id,
            'total_detections': len(objects),
        }

        return json.dumps(scene_context)


def main(args: Optional[List[str]] = None) -> None:
    """Entry point for the SensorFusionNode.

    Initializes ROS 2, creates the node, spins it, and handles
    graceful shutdown.

    Args:
        args: Command-line arguments passed to rclpy.init.
    """
    rclpy.init(args=args)
    node = SensorFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('SensorFusionNode interrupted by user.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
