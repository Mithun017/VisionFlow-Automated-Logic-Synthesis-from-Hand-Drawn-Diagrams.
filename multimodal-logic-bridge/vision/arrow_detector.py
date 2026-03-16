"""
Arrow Detection Module

Detects arrows connecting workflow shapes to establish
relationships and flow direction in the diagram.

Uses line detection and arrowhead recognition.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


@dataclass
class DetectedArrow:
    """Represents a detected arrow in the image."""
    start_point: Tuple[int, int]
    end_point: Tuple[int, int]
    direction: Tuple[float, float]  # Normalized direction vector
    confidence: float
    arrowhead_location: Optional[Tuple[int, int]] = None
    label: Optional[str] = None  # For decision branches (Yes/No)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'start_point': self.start_point,
            'end_point': self.end_point,
            'direction': self.direction,
            'confidence': self.confidence,
            'arrowhead_location': self.arrowhead_location,
            'label': self.label
        }


class ArrowDetector:
    """
    Detects arrows in workflow diagrams.

    Pipeline:
    1. Line detection using Hough Transform
    2. Arrowhead detection using template matching or contour analysis
    3. Direction determination from arrowhead location
    4. Association with nearby shapes
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize arrow detector.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}

        # Hough transform parameters
        self.hough_threshold = self.config.get('hough_threshold', 50)
        self.min_line_length = self.config.get('min_line_length', 30)
        self.max_line_gap = self.config.get('max_line_gap', 10)

        # Arrow detection parameters
        self.arrowhead_min_area = self.config.get('arrowhead_min_area', 20)
        self.arrowhead_max_area = self.config.get('arrowhead_max_area', 500)
        self.line_thickness_tolerance = self.config.get('line_thickness_tolerance', 5)

    def detect(self, image: np.ndarray,
               edges: np.ndarray,
               shapes: Optional[List] = None) -> List[DetectedArrow]:
        """
        Detect arrows in the image.

        Args:
            image: Original image (for context)
            edges: Edge-detected image
            shapes: List of detected shapes (to avoid false positives)

        Returns:
            List of detected arrows
        """
        logger.info("Starting arrow detection")

        arrows = []

        # Method 1: Line detection with arrowhead analysis
        lines = self._detect_lines(edges)
        logger.debug(f"Detected {len(lines)} raw lines")

        # Method 2: Contour-based arrow detection
        contour_arrows = self._detect_arrow_contours(edges)
        logger.debug(f"Detected {len(contour_arrows)} arrows via contours")

        arrows.extend(contour_arrows)

        # Filter arrows that are inside shapes
        if shapes:
            arrows = self._filter_arrows_in_shapes(arrows, shapes)

        # Merge duplicate detections
        arrows = self._merge_duplicate_arrows(arrows)

        logger.info(f"Arrow detection complete: {len(arrows)} arrows found")
        return arrows

    def _detect_lines(self, edges: np.ndarray) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """
        Detect straight lines using Probabilistic Hough Transform.
        """
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap
        )

        if lines is None:
            return []

        line_segments = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            line_segments.append(((x1, y1), (x2, y2)))

        return line_segments

    def _detect_arrow_contours(self, edges: np.ndarray) -> List[DetectedArrow]:
        """
        Detect arrows by finding arrowhead-shaped contours.

        Arrowheads typically have a distinctive triangular shape.
        """
        arrows = []

        # Dilate edges to connect arrow components
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(
            dilated,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            if not (self.arrowhead_min_area < area < self.arrowhead_max_area):
                continue

            # Approximate polygon
            epsilon = 0.04 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)

            # Arrowheads typically have 3-7 vertices
            if 3 <= len(approx) <= 7:
                # Check for triangular characteristics
                if self._is_arrowhead_shape(approx):
                    # Find the tip and base of the arrowhead
                    tip, base_center = self._find_arrowhead_points(approx)

                    # Extend from base to find line
                    line_start = self._extend_line_from_arrowhead(
                        edges, tip, base_center
                    )

                    if line_start:
                        direction = self._calculate_direction(line_start, tip)
                        confidence = self._calculate_arrow_confidence(contour, approx)

                        arrows.append(DetectedArrow(
                            start_point=line_start,
                            end_point=tip,
                            direction=direction,
                            confidence=confidence,
                            arrowhead_location=tip
                        ))

        return arrows

    def _is_arrowhead_shape(self, approx: np.ndarray) -> bool:
        """
        Check if a contour has arrowhead-like characteristics.

        Arrowheads are typically triangular with a pointed tip.
        """
        if len(approx) < 3:
            return False

        # Calculate convexity
        contour = approx.reshape(-1, 1, 2)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        contour_area = cv2.contourArea(contour)

        if hull_area == 0:
            return False

        solidity = contour_area / hull_area

        # Arrowheads are typically convex with solidity > 0.8
        return solidity > 0.8

    def _find_arrowhead_points(self, approx: np.ndarray) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """
        Find the tip and base center of an arrowhead.

        The tip is typically the point farthest from the centroid.
        """
        points = approx.reshape(-1, 2)

        # Calculate centroid
        centroid = np.mean(points, axis=0)

        # Find point farthest from centroid (tip)
        distances = np.linalg.norm(points - centroid, axis=1)
        tip_idx = np.argmax(distances)
        tip = tuple(points[tip_idx])

        # Base center is the centroid of remaining points
        remaining = np.delete(points, tip_idx, axis=0)
        base_center = tuple(np.mean(remaining, axis=0).astype(int))

        return tip, base_center

    def _extend_line_from_arrowhead(self, edges: np.ndarray,
                                    tip: Tuple[int, int],
                                    base_center: Tuple[int, int],
                                    max_length: int = 200) -> Optional[Tuple[int, int]]:
        """
        Extend a line from the arrowhead base to find the connecting line.
        """
        # Direction from tip to base (reverse of arrow direction)
        dx = base_center[0] - tip[0]
        dy = base_center[1] - tip[1]

        # Normalize
        length = np.sqrt(dx**2 + dy**2)
        if length == 0:
            return None

        dx, dy = dx / length, dy / length

        # Step along the line looking for edge pixels
        x, y = float(base_center[0]), float(base_center[1])
        steps = 0
        last_edge_point = base_center

        while steps < max_length:
            x += dx
            y += dy

            xi, yi = int(x), int(y)

            # Check bounds
            if not (0 <= yi < edges.shape[0] and 0 <= xi < edges.shape[1]):
                break

            # Check if we're still on an edge
            if edges[yi, xi] > 0:
                last_edge_point = (xi, yi)
            else:
                # Check if we've moved away from edges for a while
                if steps > 20:
                    break

            steps += 1

        return last_edge_point

    def _calculate_direction(self, start: Tuple[int, int],
                            end: Tuple[int, int]) -> Tuple[float, float]:
        """Calculate normalized direction vector."""
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = np.sqrt(dx**2 + dy**2)

        if length == 0:
            return (0.0, 0.0)

        return (dx / length, dy / length)

    def _calculate_arrow_confidence(self, contour: np.ndarray,
                                     approx: np.ndarray) -> float:
        """Calculate confidence score for arrow detection."""
        # Factors: area consistency, vertex count, convexity
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            return 0.0

        # Circularity (arrowheads are not circular)
        circularity = 4 * np.pi * area / (perimeter ** 2)

        # Ideal arrowhead has circularity between 0.3 and 0.6
        circularity_score = 1.0 - abs(0.45 - circularity) * 2

        # Vertex count score (ideal: 3-5)
        vertex_score = 1.0 if 3 <= len(approx) <= 5 else 0.5

        return min(1.0, (circularity_score + vertex_score) / 2)

    def _filter_arrows_in_shapes(self, arrows: List[DetectedArrow],
                                  shapes: List) -> List[DetectedArrow]:
        """
        Remove arrows that are inside detected shapes.

        These are likely internal features, not connecting arrows.
        """
        filtered = []

        for arrow in arrows:
            is_inside = False

            for shape in shapes:
                x, y, w, h = shape.bbox

                # Check if arrow points are inside shape bbox
                start_in = (x < arrow.start_point[0] < x + w and
                           y < arrow.start_point[1] < y + h)
                end_in = (x < arrow.end_point[0] < x + w and
                         y < arrow.end_point[1] < y + h)

                if start_in and end_in:
                    is_inside = True
                    break

            if not is_inside:
                filtered.append(arrow)

        return filtered

    def _merge_duplicate_arrows(self, arrows: List[DetectedArrow],
                                  distance_threshold: float = 20.0) -> List[DetectedArrow]:
        """
        Merge arrows that are likely duplicates of the same connection.
        """
        if not arrows:
            return arrows

        merged = []
        used = set()

        for i, arrow1 in enumerate(arrows):
            if i in used:
                continue

            # Find similar arrows
            similar_arrows = [arrow1]

            for j in range(i + 1, len(arrows)):
                if j in used:
                    continue

                arrow2 = arrows[j]

                # Check if arrows are similar
                start_dist = np.linalg.norm(
                    np.array(arrow1.start_point) - np.array(arrow2.start_point)
                )
                end_dist = np.linalg.norm(
                    np.array(arrow1.end_point) - np.array(arrow2.end_point)
                )

                if start_dist < distance_threshold and end_dist < distance_threshold:
                    similar_arrows.append(arrow2)
                    used.add(j)

            # Keep the highest confidence arrow
            best_arrow = max(similar_arrows, key=lambda a: a.confidence)
            merged.append(best_arrow)

        return merged

    def associate_arrows_with_shapes(self, arrows: List[DetectedArrow],
                                      shapes: List) -> Dict[int, Dict[str, Any]]:
        """
        Associate arrows with their source and target shapes.

        Returns a mapping of arrow index to source and target shape indices.
        """
        associations = {}

        for i, arrow in enumerate(arrows):
            source_shape = None
            target_shape = None
            min_source_dist = float('inf')
            min_target_dist = float('inf')

            for j, shape in enumerate(shapes):
                # Calculate distance from arrow endpoints to shape center
                shape_center = shape.center

                start_dist = np.linalg.norm(
                    np.array(arrow.start_point) - np.array(shape_center)
                )
                end_dist = np.linalg.norm(
                    np.array(arrow.end_point) - np.array(shape_center)
                )

                # Arrow points away from source, toward target
                if start_dist < min_source_dist:
                    min_source_dist = start_dist
                    source_shape = j

                if end_dist < min_target_dist:
                    min_target_dist = end_dist
                    target_shape = j

            associations[i] = {
                'arrow': arrow,
                'source_shape': source_shape,
                'target_shape': target_shape,
                'source_distance': min_source_dist,
                'target_distance': min_target_dist
            }

        return associations

    def visualize(self, image: np.ndarray,
                  arrows: List[DetectedArrow]) -> np.ndarray:
        """
        Draw detected arrows on image for visualization.
        """
        vis_image = image.copy()

        for arrow in arrows:
            # Draw line
            cv2.line(vis_image, arrow.start_point, arrow.end_point,
                    (0, 255, 255), 2)

            # Draw arrowhead
            if arrow.arrowhead_location:
                cv2.circle(vis_image, arrow.arrowhead_location, 8,
                          (0, 0, 255), -1)

            # Draw direction indicator
            mid_x = (arrow.start_point[0] + arrow.end_point[0]) // 2
            mid_y = (arrow.start_point[1] + arrow.end_point[1]) // 2

            # Draw arrow direction
            dx = int(arrow.direction[0] * 20)
            dy = int(arrow.direction[1] * 20)
            cv2.arrowedLine(vis_image, (mid_x - dx, mid_y - dy),
                          (mid_x + dx, mid_y + dy), (255, 0, 0), 2)

        return vis_image


def detect_arrows(image: np.ndarray,
                 edges: np.ndarray,
                 shapes: Optional[List] = None) -> List[DetectedArrow]:
    """
    Convenience function for arrow detection.

    Args:
        image: Input image
        edges: Edge-detected image
        shapes: Optional list of detected shapes

    Returns:
        List of detected arrows
    """
    detector = ArrowDetector()
    return detector.detect(image, edges, shapes)
