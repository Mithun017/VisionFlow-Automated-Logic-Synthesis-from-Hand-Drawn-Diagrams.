"""
Shape Detection Module

Detects workflow diagram shapes (rectangles, diamonds, circles/ovals)
using contour analysis and geometric heuristics.

Can be extended to use YOLOv8 for more robust detection.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ShapeType(Enum):
    """Types of shapes in workflow diagrams."""
    RECTANGLE = "rectangle"      # Process steps
    DIAMOND = "diamond"          # Decision points
    CIRCLE = "circle"            # Start/End points
    OVAL = "oval"                # Alternative start/end
    UNKNOWN = "unknown"


@dataclass
class DetectedShape:
    """Represents a detected shape in the image."""
    shape_type: ShapeType
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    contour: np.ndarray
    confidence: float
    aspect_ratio: float
    area: float
    center: Tuple[int, int]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'shape_type': self.shape_type.value,
            'bbox': self.bbox,
            'confidence': self.confidence,
            'aspect_ratio': self.aspect_ratio,
            'area': self.area,
            'center': self.center
        }


class ShapeDetector:
    """
    Detects workflow diagram shapes from preprocessed images.

    Uses geometric analysis of contours to classify shapes:
    - Rectangles: Process steps
    - Diamonds: Decision points (rotated squares)
    - Circles/Ovals: Start/End points
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize shape detector.

        Args:
            config: Configuration dictionary with detection parameters
        """
        self.config = config or {}

        # Detection thresholds
        self.min_area = self.config.get('min_area', 500)
        self.max_area_ratio = self.config.get('max_area_ratio', 0.5)
        self.epsilon_factor = self.config.get('epsilon_factor', 0.02)

        # Shape classification thresholds
        self.rectangle_aspect_range = self.config.get('rectangle_aspect_range', (0.3, 3.0))
        self.diamond_aspect_range = self.config.get('diamond_aspect_range', (0.5, 2.0))
        self.circle_circularity_min = self.config.get('circle_circularity_min', 0.7)

    def detect(self, image: np.ndarray,
               binary_image: np.ndarray) -> List[DetectedShape]:
        """
        Detect shapes in the preprocessed image.

        Args:
            image: Original or denoised image (for context)
            binary_image: Binary image from preprocessing

        Returns:
            List of detected shapes
        """
        logger.info("Starting shape detection")

        # Find contours
        contours, hierarchy = cv2.findContours(
            binary_image.copy(),
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )

        logger.debug(f"Found {len(contours)} raw contours")

        shapes = []
        image_area = image.shape[0] * image.shape[1]
        max_area = image_area * self.max_area_ratio

        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)

            # Filter by area
            if area < self.min_area or area > max_area:
                continue

            # Get shape classification
            shape = self._classify_shape(contour, area)

            if shape:
                shapes.append(shape)
                logger.debug(f"Detected {shape.shape_type.value} at {shape.bbox}")

        # Merge overlapping detections
        shapes = self._merge_overlapping_shapes(shapes)

        logger.info(f"Shape detection complete: {len(shapes)} shapes found")
        return shapes

    def _classify_shape(self, contour: np.ndarray,
                        area: float) -> Optional[DetectedShape]:
        """
        Classify a contour into a shape type.

        Uses geometric properties:
        - Number of vertices (after polygon approximation)
        - Aspect ratio
        - Circularity (4π × Area / Perimeter²)
        """
        # Calculate perimeter and approximate polygon
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return None

        epsilon = self.epsilon_factor * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Get bounding box
        x, y, w, h = cv2.boundingRect(approx)
        aspect_ratio = float(w) / h if h > 0 else 0

        # Calculate center
        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx, cy = x + w // 2, y + h // 2

        # Calculate circularity
        circularity = 4 * np.pi * area / (perimeter ** 2)

        # Classify based on properties
        num_vertices = len(approx)
        shape_type = ShapeType.UNKNOWN
        confidence = 0.0

        if num_vertices == 4:
            # Could be rectangle or diamond
            # Check angles to distinguish
            angles = self._calculate_angles(approx)
            has_right_angles = any(80 < abs(a) < 100 for a in angles)

            if has_right_angles and self._in_range(aspect_ratio, self.rectangle_aspect_range):
                shape_type = ShapeType.RECTANGLE
                confidence = min(1.0, circularity * 1.5)  # Rectangles have lower circularity
            elif self._in_range(aspect_ratio, self.diamond_aspect_range):
                shape_type = ShapeType.DIAMOND
                confidence = 0.8

        elif num_vertices > 6 or circularity > self.circle_circularity_min:
            # Likely circle or oval
            if 0.8 < aspect_ratio < 1.2:
                shape_type = ShapeType.CIRCLE
                confidence = circularity
            else:
                shape_type = ShapeType.OVAL
                confidence = circularity * 0.9

        if shape_type == ShapeType.UNKNOWN:
            return None

        return DetectedShape(
            shape_type=shape_type,
            bbox=(x, y, w, h),
            contour=contour,
            confidence=confidence,
            aspect_ratio=aspect_ratio,
            area=area,
            center=(cx, cy)
        )

    def _calculate_angles(self, approx: np.ndarray) -> List[float]:
        """Calculate interior angles of a polygon."""
        angles = []
        for i in range(len(approx)):
            p1 = approx[i][0]
            p2 = approx[(i + 1) % len(approx)][0]
            p3 = approx[(i + 2) % len(approx)][0]

            v1 = p1 - p2
            v2 = p3 - p2

            angle = np.degrees(np.arctan2(v2[1], v2[0]) - np.arctan2(v1[1], v1[0]))
            angles.append(abs(angle))
        return angles

    def _in_range(self, value: float, range_tuple: Tuple[float, float]) -> bool:
        """Check if value is within range."""
        return range_tuple[0] <= value <= range_tuple[1]

    def _merge_overlapping_shapes(self, shapes: List[DetectedShape],
                                   iou_threshold: float = 0.3) -> List[DetectedShape]:
        """
        Merge shapes that significantly overlap (likely duplicates).

        Keeps the shape with higher confidence when merging.
        """
        if not shapes:
            return shapes

        # Sort by confidence (descending)
        shapes = sorted(shapes, key=lambda s: s.confidence, reverse=True)

        merged = []
        used = set()

        for i, shape in enumerate(shapes):
            if i in used:
                continue

            merged.append(shape)

            # Find overlapping shapes
            for j in range(i + 1, len(shapes)):
                if j in used:
                    continue

                other = shapes[j]
                iou = self._calculate_iou(shape.bbox, other.bbox)

                if iou > iou_threshold:
                    used.add(j)

        return merged

    def _calculate_iou(self, bbox1: Tuple[int, ...],
                       bbox2: Tuple[int, ...]) -> float:
        """Calculate Intersection over Union for two bounding boxes."""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        # Calculate intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0

        intersection = (xi2 - xi1) * (yi2 - yi1)

        # Calculate union
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def visualize(self, image: np.ndarray,
                  shapes: List[DetectedShape]) -> np.ndarray:
        """
        Draw detected shapes on image for visualization.

        Args:
            image: Input image
            shapes: List of detected shapes

        Returns:
            Image with shapes drawn
        """
        vis_image = image.copy()

        colors = {
            ShapeType.RECTANGLE: (0, 255, 0),    # Green
            ShapeType.DIAMOND: (0, 0, 255),      # Red
            ShapeType.CIRCLE: (255, 0, 0),        # Blue
            ShapeType.OVAL: (255, 255, 0),        # Cyan
            ShapeType.UNKNOWN: (128, 128, 128)  # Gray
        }

        for shape in shapes:
            x, y, w, h = shape.bbox
            color = colors.get(shape.shape_type, (128, 128, 128))

            # Draw bounding box
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 2)

            # Draw contour
            cv2.drawContours(vis_image, [shape.contour], -1, color, 2)

            # Draw center
            cv2.circle(vis_image, shape.center, 5, (0, 0, 0), -1)

            # Label
            label = f"{shape.shape_type.value}: {shape.confidence:.2f}"
            cv2.putText(vis_image, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return vis_image


class YOLOShapeDetector:
    """
    YOLOv8-based shape detector for more robust detection.

    This is a placeholder implementation that would use a trained
    YOLOv8 model for shape detection. The model would need to be
    trained on a dataset of whiteboard diagram shapes.
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize YOLO detector.

        Args:
            model_path: Path to trained YOLOv8 model
        """
        self.model_path = model_path
        self.model = None

        if model_path:
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                logger.info(f"Loaded YOLO model from {model_path}")
            except ImportError:
                logger.warning("ultralytics not installed, falling back to contour detection")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")

    def detect(self, image: np.ndarray) -> List[DetectedShape]:
        """
        Detect shapes using YOLO model.

        Falls back to contour-based detection if model not available.
        """
        if self.model is None:
            logger.warning("YOLO model not available, using fallback")
            # Convert to binary and use contour detector
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            fallback = ShapeDetector()
            return fallback.detect(image, binary)

        results = self.model(image)
        shapes = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())

                # Map YOLO classes to ShapeTypes
                class_map = {
                    0: ShapeType.RECTANGLE,
                    1: ShapeType.DIAMOND,
                    2: ShapeType.CIRCLE,
                    3: ShapeType.OVAL
                }

                shape_type = class_map.get(cls, ShapeType.UNKNOWN)

                shapes.append(DetectedShape(
                    shape_type=shape_type,
                    bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                    contour=np.array([]),  # YOLO doesn't provide contours
                    confidence=float(conf),
                    aspect_ratio=(x2 - x1) / (y2 - y1) if y2 > y1 else 1,
                    area=(x2 - x1) * (y2 - y1),
                    center=(int((x1 + x2) / 2), int((y1 + y2) / 2))
                ))

        return shapes


def detect_shapes(image: np.ndarray,
                binary_image: np.ndarray,
                use_yolo: bool = False,
                model_path: Optional[str] = None) -> List[DetectedShape]:
    """
    Convenience function for shape detection.

    Args:
        image: Input image
        binary_image: Binary preprocessed image
        use_yolo: Whether to use YOLO detection
        model_path: Path to YOLO model

    Returns:
        List of detected shapes
    """
    if use_yolo and model_path:
        detector = YOLOShapeDetector(model_path)
    else:
        detector = ShapeDetector()

    return detector.detect(image, binary_image)
