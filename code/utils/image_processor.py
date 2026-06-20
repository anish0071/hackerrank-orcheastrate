"""
utils/image_processor.py
Guardrails layer: validates submitted images for quality and usability.

Checks:
  - Blur detection (Laplacian variance)
  - Low-light detection (average brightness)
  - Crop / size check (minimum resolution)
  - Basic authenticity heuristics (no external API needed)
"""

import os
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ─── Thresholds ───────────────────────────────────────────────────────────────
BLUR_THRESHOLD = 80.0         # Laplacian variance below this → blurry
BRIGHTNESS_THRESHOLD = 40.0   # Mean pixel brightness below this → low light
MIN_RESOLUTION = (100, 100)   # (width, height) minimum acceptable image size
HIGH_BRIGHTNESS_THRESHOLD = 240.0  # Above this → possible glare/overexposure


class ImageProcessor:
    """
    Validates image quality for insurance claim processing.
    All checks are local — no external API calls.
    """

    def __init__(self):
        pass

    def check_blur(self, image: np.ndarray) -> dict:
        """
        Detect if an image is too blurry using Laplacian variance.

        Args:
            image: BGR image as numpy array.

        Returns:
            dict: {"is_blurry": bool, "laplacian_var": float}
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return {
            "is_blurry": lap_var < BLUR_THRESHOLD,
            "laplacian_var": round(lap_var, 2),
        }

    def check_low_light(self, image: np.ndarray) -> dict:
        """
        Detect if an image is too dark or overexposed.

        Args:
            image: BGR image as numpy array.

        Returns:
            dict: {"is_low_light": bool, "is_overexposed": bool, "brightness": float}
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        return {
            "is_low_light": brightness < BRIGHTNESS_THRESHOLD,
            "is_overexposed": brightness > HIGH_BRIGHTNESS_THRESHOLD,
            "brightness": round(brightness, 2),
        }

    def check_cropping(self, image: np.ndarray) -> dict:
        """
        Check if the image resolution is sufficient for analysis.

        Args:
            image: BGR image as numpy array.

        Returns:
            dict: {"is_too_small": bool, "width": int, "height": int}
        """
        h, w = image.shape[:2]
        return {
            "is_too_small": w < MIN_RESOLUTION[0] or h < MIN_RESOLUTION[1],
            "width": w,
            "height": h,
        }

    def check_authenticity_heuristics(self, image: np.ndarray) -> dict:
        """
        Apply basic heuristics to flag potentially manipulated images.
        These are lightweight local checks (no ML model required).

        Checks:
          - Uniform color bands (solid color fills suggest editing)
          - Extreme color saturation uniformity
          - Presence of text-like regions (not definitive, just a signal)

        Args:
            image: BGR image as numpy array.

        Returns:
            dict: {"suspicious": bool, "reason": str}
        """
        h, w = image.shape[:2]

        # Check 1: Nearly uniform image (solid color, possible overlay)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        std_dev = float(gray.std())
        if std_dev < 5.0:
            return {"suspicious": True, "reason": "Nearly uniform image (possible solid fill)"}

        # Check 2: Unusually high saturation uniformity
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        sat_std = float(hsv[:, :, 1].std())
        if sat_std < 3.0 and hsv[:, :, 1].mean() > 200:
            return {"suspicious": True, "reason": "Artificially uniform saturation"}

        # Check 3: Horizontal or vertical color bands (editing artifact)
        row_means = gray.mean(axis=1)
        col_means = gray.mean(axis=0)
        row_std = float(row_means.std())
        col_std = float(col_means.std())
        if row_std < 1.5 or col_std < 1.5:
            return {"suspicious": True, "reason": "Suspicious banding pattern"}

        return {"suspicious": False, "reason": ""}

    def validate_image(self, image_path: str) -> dict:
        """
        Run all quality checks on a single image file.

        Args:
            image_path: Absolute path to image file.

        Returns:
            dict with:
                valid (bool): Whether image is usable.
                flags (list): List of quality issue flags.
                details (dict): Raw check results.
        """
        if not os.path.exists(image_path):
            return {
                "valid": False,
                "flags": ["image_not_found"],
                "details": {},
                "path": image_path,
            }

        try:
            image = cv2.imread(image_path)
            if image is None:
                return {
                    "valid": False,
                    "flags": ["unreadable_image"],
                    "details": {},
                    "path": image_path,
                }
        except Exception as e:
            return {
                "valid": False,
                "flags": ["read_error"],
                "details": {"error": str(e)},
                "path": image_path,
            }

        flags = []
        details = {}

        # Run all checks
        blur = self.check_blur(image)
        details["blur"] = blur
        if blur["is_blurry"]:
            flags.append("blurry_image")

        light = self.check_low_light(image)
        details["light"] = light
        if light["is_low_light"]:
            flags.append("low_light")
        if light["is_overexposed"]:
            flags.append("overexposed")

        crop = self.check_cropping(image)
        details["crop"] = crop
        if crop["is_too_small"]:
            flags.append("cropped_or_obstructed")

        auth = self.check_authenticity_heuristics(image)
        details["authenticity"] = auth
        if auth["suspicious"]:
            flags.append("non_original_image")

        valid = len(flags) == 0

        return {
            "valid": valid,
            "flags": flags if flags else ["none"],
            "details": details,
            "path": image_path,
        }

    def validate_all_images(self, image_paths: list) -> dict:
        """
        Validate a list of images and aggregate results.

        Args:
            image_paths: List of image paths.

        Returns:
            dict with:
                any_valid (bool): At least one image is valid.
                all_flags (list): Deduplicated flags from all images.
                valid_count (int): Number of valid images.
                results (list): Per-image validation results.
        """
        results = [self.validate_image(p) for p in image_paths]
        all_flags = []
        valid_count = 0

        for res in results:
            if res["valid"]:
                valid_count += 1
            for flag in res["flags"]:
                if flag not in all_flags and flag != "none":
                    all_flags.append(flag)

        return {
            "any_valid": valid_count > 0,
            "all_flags": all_flags if all_flags else ["none"],
            "valid_count": valid_count,
            "results": results,
        }


# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pathlib
    repo_root = pathlib.Path(__file__).parent.parent.parent
    sample_img = str(repo_root / "dataset/images/sample/case_001/img_1.jpg")

    processor = ImageProcessor()
    result = processor.validate_image(sample_img)
    print("Image validation result:")
    for k, v in result.items():
        if k != "details":
            print(f"  {k}: {v}")
    print("  Details:")
    for k, v in result["details"].items():
        print(f"    {k}: {v}")
