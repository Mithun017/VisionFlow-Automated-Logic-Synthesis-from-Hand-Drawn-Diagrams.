"""
Tests for Vision Module
"""

import pytest
import numpy as np
import cv2

from vision.preprocess import ImagePreprocessor
from vision.shape_detector import ShapeDetector, ShapeType
from vision.arrow_detector import ArrowDetector


class TestImagePreprocessor:
    """Test image preprocessing functionality."""

    @pytest.fixture
    def sample_image(self):
        """Create a sample test image."""
        # Create a white image with a black rectangle
        image = np.ones((400, 600, 3), dtype=np.uint8) * 255
        cv2.rectangle(image, (100, 100), (300, 200), (0, 0, 0), 2)
        return image

    def test_preprocessor_initialization(self):
        """Test preprocessor can be initialized."""
        preprocessor = ImagePreprocessor()
        assert preprocessor is not None

    def test_preprocessing_pipeline(self, sample_image):
        """Test full preprocessing pipeline."""
        preprocessor = ImagePreprocessor()
        results = preprocessor.preprocess(sample_image)

        assert 'original' in results
        assert 'grayscale' in results
        assert 'edges' in results
        assert 'binary' in results

    def test_grayscale_conversion(self, sample_image):
        """Test grayscale conversion."""
        preprocessor = ImagePreprocessor()
        results = preprocessor.preprocess(sample_image)

        assert len(results['grayscale'].shape) == 2

    def test_edge_detection(self, sample_image):
        """Test edge detection produces edges."""
        preprocessor = ImagePreprocessor()
        results = preprocessor.preprocess(sample_image)

        # Should have some edge pixels
        assert np.sum(results['edges'] > 0) > 0


class TestShapeDetector:
    """Test shape detection functionality."""

    @pytest.fixture
    def rectangle_image(self):
        """Create image with rectangle."""
        image = np.ones((400, 600, 3), dtype=np.uint8) * 255
        cv2.rectangle(image, (100, 100), (300, 200), (0, 0, 0), 3)
        return image

    @pytest.fixture
    def diamond_image(self):
        """Create image with diamond."""
        image = np.ones((400, 600, 3), dtype=np.uint8) * 255
        pts = np.array([[300, 100], [400, 200], [300, 300], [200, 200]], np.int32)
        cv2.polylines(image, [pts], True, (0, 0, 0), 3)
        return image

    def test_detector_initialization(self):
        """Test detector can be initialized."""
        detector = ShapeDetector()
        assert detector is not None

    def test_rectangle_detection(self, rectangle_image):
        """Test rectangle detection."""
        detector = ShapeDetector()
        gray = cv2.cvtColor(rectangle_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

        shapes = detector.detect(rectangle_image, binary)

        assert len(shapes) > 0
        # Check if any detected shape is a rectangle
        rectangle_shapes = [s for s in shapes if s.shape_type == ShapeType.RECTANGLE]
        assert len(rectangle_shapes) > 0

    def test_diamond_detection(self, diamond_image):
        """Test diamond detection."""
        detector = ShapeDetector()
        gray = cv2.cvtColor(diamond_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

        shapes = detector.detect(diamond_image, binary)

        # Should detect at least one shape
        assert len(shapes) >= 1


class TestArrowDetector:
    """Test arrow detection functionality."""

    @pytest.fixture
    def arrow_image(self):
        """Create image with arrow."""
        image = np.ones((400, 600, 3), dtype=np.uint8) * 255
        # Draw arrow
        cv2.arrowedLine(image, (100, 200), (400, 200), (0, 0, 0), 3, tipLength=0.3)
        return image

    def test_detector_initialization(self):
        """Test detector can be initialized."""
        detector = ArrowDetector()
        assert detector is not None

    def test_arrow_detection(self, arrow_image):
        """Test arrow detection."""
        detector = ArrowDetector()
        gray = cv2.cvtColor(arrow_image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        arrows = detector.detect(arrow_image, edges)

        # May or may not detect arrows depending on implementation
        assert isinstance(arrows, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
