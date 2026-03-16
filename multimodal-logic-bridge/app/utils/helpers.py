"""
Utility Helpers

Common utility functions used across the application.
"""

import base64
import io
import logging
from typing import Optional, Tuple
from pathlib import Path

import numpy as np
from PIL import Image
import cv2

logger = logging.getLogger(__name__)


def image_to_base64(image: np.ndarray, format: str = "png") -> str:
    """
    Convert numpy image to base64 string.

    Args:
        image: Input image (numpy array)
        format: Image format (png, jpg)

    Returns:
        Base64 encoded string
    """
    # Convert BGR to RGB if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image

    pil_image = Image.fromarray(image_rgb)
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format.upper())
    return base64.b64encode(buffer.getvalue()).decode()


def base64_to_image(base64_string: str) -> np.ndarray:
    """
    Convert base64 string to numpy image.

    Args:
        base64_string: Base64 encoded image

    Returns:
        Numpy array (BGR format)
    """
    image_data = base64.b64decode(base64_string)
    nparr = np.frombuffer(image_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def save_image(image: np.ndarray, path: str) -> bool:
    """
    Save image to file.

    Args:
        image: Image to save
        path: Output path

    Returns:
        True if successful
    """
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return cv2.imwrite(path, image)
    except Exception as e:
        logger.error(f"Failed to save image: {e}")
        return False


def load_image(path: str) -> Optional[np.ndarray]:
    """
    Load image from file.

    Args:
        path: Image path

    Returns:
        Image array or None if failed
    """
    try:
        image = cv2.imread(path)
        if image is None:
            logger.error(f"Could not load image from {path}")
        return image
    except Exception as e:
        logger.error(f"Failed to load image: {e}")
        return None


def resize_image(image: np.ndarray,
                max_size: Tuple[int, int] = (1024, 1024)) -> np.ndarray:
    """
    Resize image to fit within max_size while maintaining aspect ratio.

    Args:
        image: Input image
        max_size: Maximum (width, height)

    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    max_w, max_h = max_size

    if w <= max_w and h <= max_h:
        return image

    scale = min(max_w / w, max_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def calculate_iou(box1: Tuple[int, int, int, int],
                 box2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union for two bounding boxes.

    Args:
        box1: (x, y, w, h)
        box2: (x, y, w, h)

    Returns:
        IoU value between 0 and 1
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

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


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing/replacing invalid characters.

    Args:
        filename: Original filename

    Returns:
        Sanitized filename
    """
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    return filename.strip('. ')


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted string
    """
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"


def truncate_string(s: str, max_length: int = 100,
                   suffix: str = "...") -> str:
    """
    Truncate a string to maximum length.

    Args:
        s: Input string
        max_length: Maximum length
        suffix: Suffix to add if truncated

    Returns:
        Truncated string
    """
    if len(s) <= max_length:
        return s
    return s[:max_length - len(suffix)] + suffix
