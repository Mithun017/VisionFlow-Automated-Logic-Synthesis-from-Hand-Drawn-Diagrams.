"""
OCR Module for Handwriting Recognition

Extracts text from handwritten whiteboard content using EasyOCR
or TrOCR. Handles preprocessing specific to handwriting.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class TextRegion:
    """Represents a region of detected text."""
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    center: Tuple[int, int]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'text': self.text,
            'confidence': self.confidence,
            'bbox': self.bbox,
            'center': self.center
        }


class HandwritingOCR:
    """
    OCR engine for extracting handwritten text from whiteboard images.

    Supports multiple backends:
    - EasyOCR: General purpose, supports multiple languages
    - TrOCR: Transformer-based, better for handwriting
    - Tesseract: Fallback option
    """

    def __init__(self, backend: str = "easyocr",
                 languages: List[str] = None,
                 config: Optional[Dict[str, Any]] = None):
        """
        Initialize OCR engine.

        Args:
            backend: OCR backend to use ('easyocr', 'trocr', 'tesseract')
            languages: List of language codes
            config: Additional configuration
        """
        self.backend = backend
        self.languages = languages or ['en']
        self.config = config or {}
        self.reader = None

        self._initialize_backend()

    def _initialize_backend(self):
        """Initialize the selected OCR backend."""
        if self.backend == "easyocr":
            try:
                import easyocr
                gpu = self.config.get('use_gpu', False)
                self.reader = easyocr.Reader(self.languages, gpu=gpu)
                logger.info(f"Initialized EasyOCR with languages: {self.languages}")
            except ImportError:
                logger.error("EasyOCR not installed. Install with: pip install easyocr")
                raise

        elif self.backend == "trocr":
            try:
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                self.processor = TrOCRProcessor.from_pretrained(
                    self.config.get('model', 'microsoft/trocr-base-handwritten')
                )
                self.model = VisionEncoderDecoderModel.from_pretrained(
                    self.config.get('model', 'microsoft/trocr-base-handwritten')
                )
                logger.info("Initialized TrOCR model")
            except ImportError:
                logger.error("Transformers not installed. Install with: pip install transformers")
                raise

        elif self.backend == "tesseract":
            try:
                import pytesseract
                self.reader = pytesseract
                logger.info("Initialized Tesseract OCR")
            except ImportError:
                logger.error("Pytesseract not installed. Install with: pip install pytesseract")
                raise

        else:
            raise ValueError(f"Unknown OCR backend: {self.backend}")

    def extract_text(self, image: np.ndarray,
                    regions: Optional[List[Tuple[int, int, int, int]]] = None) -> List[TextRegion]:
        """
        Extract text from image.

        Args:
            image: Input image (BGR or grayscale)
            regions: Optional list of regions to process (x, y, w, h)
                    If None, processes entire image

        Returns:
            List of detected text regions
        """
        if self.backend == "easyocr":
            return self._extract_easyocr(image, regions)
        elif self.backend == "trocr":
            return self._extract_trocr(image, regions)
        elif self.backend == "tesseract":
            return self._extract_tesseract(image, regions)

        return []

    def _extract_easyocr(self, image: np.ndarray,
                         regions: Optional[List[Tuple]]) -> List[TextRegion]:
        """Extract text using EasyOCR."""
        if regions:
            # Process specific regions
            results = []
            for x, y, w, h in regions:
                roi = image[y:y+h, x:x+w]
                if roi.size == 0:
                    continue

                region_results = self.reader.readtext(roi)
                for bbox, text, conf in region_results:
                    # Adjust bbox to image coordinates
                    adjusted_bbox = (
                        int(bbox[0][0]) + x,
                        int(bbox[0][1]) + y,
                        int(bbox[2][0] - bbox[0][0]),
                        int(bbox[2][1] - bbox[0][1])
                    )
                    center = (x + w // 2, y + h // 2)
                    results.append(TextRegion(
                        text=text,
                        confidence=conf,
                        bbox=adjusted_bbox,
                        center=center
                    ))
            return results
        else:
            # Process entire image
            results = self.reader.readtext(image)
            return [
                TextRegion(
                    text=text,
                    confidence=conf,
                    bbox=(int(bbox[0][0]), int(bbox[0][1]),
                          int(bbox[2][0] - bbox[0][0]),
                          int(bbox[2][1] - bbox[0][1])),
                    center=(int((bbox[0][0] + bbox[2][0]) / 2),
                           int((bbox[0][1] + bbox[2][1]) / 2))
                )
                for bbox, text, conf in results
            ]

    def _extract_trocr(self, image: np.ndarray,
                       regions: Optional[List[Tuple]]) -> List[TextRegion]:
        """Extract text using TrOCR (transformer-based)."""
        from PIL import Image as PILImage
        import torch

        if regions is None:
            # Use shape detection to find text regions
            regions = self._detect_text_regions(image)

        results = []
        for x, y, w, h in regions:
            roi = image[y:y+h, x:x+w]
            if roi.size == 0:
                continue

            # Convert to PIL
            if len(roi.shape) == 3:
                roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_image = PILImage.fromarray(roi)

            # Process with TrOCR
            pixel_values = self.processor(pil_image, return_tensors="pt").pixel_values
            generated_ids = self.model.generate(pixel_values)
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

            # TrOCR doesn't provide confidence, estimate based on text length
            confidence = 0.8 if len(text) > 0 else 0.0

            center = (x + w // 2, y + h // 2)
            results.append(TextRegion(
                text=text,
                confidence=confidence,
                bbox=(x, y, w, h),
                center=center
            ))

        return results

    def _extract_tesseract(self, image: np.ndarray,
                          regions: Optional[List[Tuple]]) -> List[TextRegion]:
        """Extract text using Tesseract OCR."""
        import pytesseract

        if regions:
            results = []
            for x, y, w, h in regions:
                roi = image[y:y+h, x:x+w]
                if roi.size == 0:
                    continue

                # Configure tesseract for handwriting
                custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvw '

                data = pytesseract.image_to_data(roi, config=custom_config, output_type=pytesseract.Output.DICT)

                for i, text in enumerate(data['text']):
                    if text.strip():
                        conf = int(data['conf'][i]) / 100.0
                        if conf > 0:
                            bbox = (
                                data['left'][i] + x,
                                data['top'][i] + y,
                                data['width'][i],
                                data['height'][i]
                            )
                            center = (bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2)
                            results.append(TextRegion(
                                text=text,
                                confidence=conf,
                                bbox=bbox,
                                center=center
                            ))
            return results
        else:
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
            results = []

            for i, text in enumerate(data['text']):
                if text.strip():
                    conf = int(data['conf'][i]) / 100.0
                    if conf > 0:
                        bbox = (data['left'][i], data['top'][i],
                               data['width'][i], data['height'][i])
                        center = (bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2)
                        results.append(TextRegion(
                            text=text,
                            confidence=conf,
                            bbox=bbox,
                            center=center
                        ))

            return results

    def _detect_text_regions(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect potential text regions using MSER or contour analysis.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Use MSER (Maximally Stable Extremal Regions) for text detection
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(gray)

        # Convert to bounding boxes
        bboxes = []
        for region in regions:
            x, y, w, h = cv2.boundingRect(region.reshape(-1, 1, 2))
            # Filter by aspect ratio and size
            if 0.1 < w/h < 10 and w > 10 and h > 10:
                bboxes.append((x, y, w, h))

        return bboxes

    def preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image specifically for OCR.

        Steps:
        1. Grayscale conversion
        2. Noise reduction
        3. Contrast enhancement
        4. Binarization
        5. Deskewing
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)

        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        # Adaptive thresholding
        binary = cv2.adaptiveThreshold(
            enhanced, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )

        return binary

    def associate_text_with_shapes(self, text_regions: List[TextRegion],
                                    shapes: List) -> Dict[int, List[TextRegion]]:
        """
        Associate text regions with nearby shapes.

        Returns a mapping of shape index to list of text regions.
        """
        associations = {i: [] for i in range(len(shapes))}

        for text in text_regions:
            closest_shape = None
            min_distance = float('inf')

            for i, shape in enumerate(shapes):
                # Calculate distance from text center to shape center
                distance = np.linalg.norm(
                    np.array(text.center) - np.array(shape.center)
                )

                # Also check if text is inside shape
                x, y, w, h = shape.bbox
                text_in_shape = (x < text.center[0] < x + w and
                                y < text.center[1] < y + h)

                if text_in_shape:
                    # Strong preference for text inside shape
                    distance = distance * 0.1

                if distance < min_distance:
                    min_distance = distance
                    closest_shape = i

            if closest_shape is not None and min_distance < 100:
                associations[closest_shape].append(text)

        return associations


def extract_text_from_image(image_path: str,
                            backend: str = "easyocr",
                            regions: Optional[List[Tuple]] = None) -> List[TextRegion]:
    """
    Convenience function to extract text from an image file.

    Args:
        image_path: Path to image file
        backend: OCR backend to use
        regions: Optional regions to process

    Returns:
        List of detected text regions
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")

    ocr = HandwritingOCR(backend=backend)
    return ocr.extract_text(image, regions)
