"""
Image Preprocessing Module

Handles noise removal, contrast normalization, and edge detection
for whiteboard images to optimize them for downstream processing.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Preprocesses whiteboard images for optimal shape and text detection.

    Pipeline:
    1. Noise reduction (bilateral filtering)
    2. Contrast enhancement (CLAHE)
    3. Edge detection (Canny)
    4. Morphological operations for cleanup
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize preprocessor with configuration.

        Args:
            config: Dictionary with preprocessing parameters
        """
        self.config = config or {}
        self.clahe_clip = self.config.get('clahe_clip', 2.0)
        self.clahe_grid = self.config.get('clahe_grid', (8, 8))
        self.canny_low = self.config.get('canny_low', 50)
        self.canny_high = self.config.get('canny_high', 150)
        self.bilateral_d = self.config.get('bilateral_d', 9)
        self.bilateral_sigma = self.config.get('bilateral_sigma', 75)

    def preprocess(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Run complete preprocessing pipeline.

        Args:
            image: Input BGR image (numpy array)

        Returns:
            Dictionary containing processed images at each stage
        """
        logger.info("Starting image preprocessing pipeline")

        results = {'original': image.copy()}

        # Step 1: Resize if image is too large
        resized = self._resize_if_needed(image)
        results['resized'] = resized

        # Step 2: Noise reduction
        denoised = self._denoise(resized)
        results['denoised'] = denoised

        # Step 3: Convert to grayscale
        gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        results['grayscale'] = gray

        # Step 4: Contrast enhancement
        enhanced = self._enhance_contrast(gray)
        results['enhanced'] = enhanced

        # Step 5: Edge detection
        edges = self._detect_edges(enhanced)
        results['edges'] = edges

        # Step 6: Binary thresholding for shape detection
        binary = self._adaptive_threshold(enhanced)
        results['binary'] = binary

        # Step 7: Morphological cleanup
        cleaned = self._morphological_cleanup(binary)
        results['cleaned'] = cleaned

        logger.info("Preprocessing pipeline completed")
        return results

    def _resize_if_needed(self, image: np.ndarray,
                          max_dimension: int = 2048) -> np.ndarray:
        """Resize image if it exceeds maximum dimensions."""
        height, width = image.shape[:2]

        if max(height, width) > max_dimension:
            scale = max_dimension / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            resized = cv2.resize(image, (new_width, new_height),
                               interpolation=cv2.INTER_AREA)
            logger.debug(f"Resized image from ({width}, {height}) to ({new_width}, {new_height})")
            return resized

        return image

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply bilateral filtering to reduce noise while preserving edges.

        Bilateral filtering is preferred over Gaussian blur because it
        preserves edge boundaries which are crucial for shape detection.
        """
        denoised = cv2.bilateralFilter(
            image,
            d=self.bilateral_d,
            sigmaColor=self.bilateral_sigma,
            sigmaSpace=self.bilateral_sigma
        )
        logger.debug("Applied bilateral filtering for noise reduction")
        return denoised

    def _enhance_contrast(self, gray_image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

        This improves local contrast, making faint whiteboard markings
        more visible while preventing over-amplification of noise.
        """
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip,
            tileGridSize=self.clahe_grid
        )
        enhanced = clahe.apply(gray_image)
        logger.debug("Applied CLAHE contrast enhancement")
        return enhanced

    def _detect_edges(self, gray_image: np.ndarray) -> np.ndarray:
        """
        Detect edges using Canny edge detector.

        Uses automatic threshold calculation based on median intensity
        if default thresholds are not specified.
        """
        if self.canny_low == 0 and self.canny_high == 0:
            # Auto-calculate thresholds using median
            median = np.median(gray_image)
            self.canny_low = int(max(0, 0.66 * median))
            self.canny_high = int(min(255, 1.33 * median))

        edges = cv2.Canny(gray_image, self.canny_low, self.canny_high)
        logger.debug(f"Edge detection with thresholds: {self.canny_low}, {self.canny_high}")
        return edges

    def _adaptive_threshold(self, gray_image: np.ndarray) -> np.ndarray:
        """
        Apply adaptive thresholding for binary image creation.

        Uses Gaussian adaptive thresholding which works well for
        whiteboard images with varying illumination.
        """
        binary = cv2.adaptiveThreshold(
            gray_image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=11,
            C=2
        )
        return binary

    def _morphological_cleanup(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Apply morphological operations to clean up binary image.

        Removes small noise and fills small gaps in shapes.
        """
        # Define kernels
        kernel_small = np.ones((3, 3), np.uint8)
        kernel_medium = np.ones((5, 5), np.uint8)

        # Close operation to fill small gaps
        closed = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel_small)

        # Open operation to remove small noise
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_small)

        # Dilate slightly to strengthen edges
        dilated = cv2.dilate(opened, kernel_small, iterations=1)

        return dilated

    def deskew(self, image: np.ndarray) -> np.ndarray:
        """
        Correct image rotation if whiteboard is tilted.

        Uses Hough line transform to detect dominant angle and rotate.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100,
                                minLineLength=100, maxLineGap=10)

        if lines is None or len(lines) == 0:
            return image

        # Calculate dominant angle
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            angles.append(angle)

        # Filter near-horizontal and near-vertical lines
        dominant_angle = np.median([a for a in angles if abs(a) < 45 or abs(a - 90) < 45])

        if abs(dominant_angle) < 1:
            return image

        # Rotate image
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, dominant_angle, 1.0)
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height),
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))

        logger.info(f"Deskewed image by {dominant_angle:.2f} degrees")
        return rotated

    def extract_regions_of_interest(self, image: np.ndarray,
                                   binary_image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Extract bounding boxes of potential shape regions.

        Returns list of (x, y, w, h) tuples for regions that might
        contain workflow elements.
        """
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        min_area = 1000  # Filter out very small regions
        max_area = image.shape[0] * image.shape[1] * 0.8  # Filter out full image

        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h

                # Filter by aspect ratio (shapes are roughly square)
                if 0.2 < aspect_ratio < 5:
                    regions.append((x, y, w, h))

        logger.debug(f"Extracted {len(regions)} regions of interest")
        return regions


def preprocess_image(image_path: str, config: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
    """
    Convenience function to preprocess an image from file path.

    Args:
        image_path: Path to input image
        config: Optional preprocessing configuration

    Returns:
        Dictionary of processed images
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")

    preprocessor = ImagePreprocessor(config)
    return preprocessor.preprocess(image)
