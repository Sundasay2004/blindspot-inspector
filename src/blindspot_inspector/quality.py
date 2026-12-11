from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class ImageQuality:
    passed: bool
    reasons: list[str]
    width: int
    height: int
    blur_score: float
    mean_brightness: float

    def to_dict(self) -> dict:
        return asdict(self)


def assess_image(
    image: np.ndarray,
    *,
    min_width: int = 96,
    min_height: int = 96,
    min_blur_score: float = 18.0,
    min_brightness: float = 25.0,
    max_brightness: float = 235.0,
) -> ImageQuality:
    """Apply simple capture-quality gates before any model decision."""
    if image is None or image.size == 0:
        return ImageQuality(False, ["Image could not be decoded"], 0, 0, 0.0, 0.0)

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    reasons: list[str] = []

    if width < min_width or height < min_height:
        reasons.append(f"Image is too small ({width}x{height}; minimum {min_width}x{min_height})")
    if blur_score < min_blur_score:
        reasons.append("Image may be blurred; capture a sharper image")
    if mean_brightness < min_brightness:
        reasons.append("Image may be underexposed")
    elif mean_brightness > max_brightness:
        reasons.append("Image may be overexposed")

    return ImageQuality(not reasons, reasons, width, height, blur_score, mean_brightness)
