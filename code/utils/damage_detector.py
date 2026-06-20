"""
utils/damage_detector.py
Tier 1: YOLOv8-based object detection for damage claims.
Detects claim objects (car, laptop, package) with high confidence.
Confidence >= 0.9 → return immediately (70% of claims).
Confidence < 0.9 → escalate to Tier 2 (Qwen).
"""

import os
from ultralytics import YOLO

# Confidence threshold for Tier 1 to return a definitive answer
TIER1_CONFIDENCE_THRESHOLD = 0.5  # object presence confidence


class DamageDetector:
    """
    YOLOv8-based detector that verifies the presence of claimed objects
    in submitted images. Acts as the fast, free Tier 1 of the pipeline.
    """

    def __init__(self, model_name: str = "yolov8n.pt"):
        """
        Load the pretrained YOLOv8 model.

        Args:
            model_name: Name of the YOLO model to load (downloads if missing).
        """
        self.model = YOLO(model_name)

        # COCO class ID → claim object category mapping
        self.class_to_category = {
            # Vehicles
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck",
            # Electronics
            63: "laptop",
            66: "keyboard",
            67: "cell phone",
            68: "oven",
            72: "tv",
            # Packages / containers
            24: "backpack",
            26: "handbag",
            28: "suitcase",
            39: "bottle",
            41: "cup",
            43: "knife",
            45: "bowl",
            73: "book",
            76: "scissors",
            77: "teddy bear",
            84: "book",
        }

        # Map YOLO category → claim object type used in CSV
        self.category_map = {
            "car": "car",
            "truck": "car",
            "bus": "car",
            "motorcycle": "car",
            "laptop": "laptop",
            "keyboard": "laptop",
            "cell phone": "laptop",
            "tv": "laptop",
            "backpack": "package",
            "handbag": "package",
            "suitcase": "package",
            "bottle": "package",
            "cup": "package",
            "bowl": "package",
            "book": "package",
            "scissors": "package",
        }

    def detect(self, image_path: str, claim_object: str) -> dict:
        """
        Run YOLOv8 detection on a single image and check if the claim object
        is present.

        Args:
            image_path: Absolute path to the image file.
            claim_object: One of 'car', 'laptop', 'package'.

        Returns:
            dict with keys:
                object_detected (bool): Whether the claim object was found.
                confidence (float): Best detection confidence (0.0–1.0).
                box (list|None): Bounding box [x1, y1, x2, y2] or None.
                label (str): Detected COCO label or 'unknown'.
                should_escalate (bool): True if confidence < threshold.
        """
        if not os.path.exists(image_path):
            return {
                "object_detected": False,
                "confidence": 0.0,
                "box": None,
                "label": "unknown",
                "should_escalate": True,
                "error": f"Image not found: {image_path}",
            }

        try:
            results = self.model(image_path, verbose=False)[0]
        except Exception as e:
            return {
                "object_detected": False,
                "confidence": 0.0,
                "box": None,
                "label": "unknown",
                "should_escalate": True,
                "error": str(e),
            }

        boxes = results.boxes
        best_conf = 0.0
        best_box = None
        detected_label = "unknown"

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            coco_name = self.model.names[cls_id]
            # Map to claim object category
            mapped = self.category_map.get(coco_name, None)

            if mapped == claim_object and conf > best_conf:
                best_conf = conf
                best_box = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                detected_label = coco_name

        object_detected = best_conf >= TIER1_CONFIDENCE_THRESHOLD
        should_escalate = best_conf < 0.9  # Escalate if not very confident

        return {
            "object_detected": object_detected,
            "confidence": round(best_conf, 4),
            "box": best_box,
            "label": detected_label,
            "should_escalate": should_escalate,
        }

    def detect_all_images(self, image_paths: list, claim_object: str) -> dict:
        """
        Run detection across multiple images for a single claim.
        Returns the best result across all images.

        Args:
            image_paths: List of image file paths.
            claim_object: One of 'car', 'laptop', 'package'.

        Returns:
            dict: Best detection result across all images, plus
                  'valid_image_count' (int) and 'results_per_image' (list).
        """
        results = []
        best_result = None
        best_conf = 0.0

        for path in image_paths:
            res = self.detect(path, claim_object)
            results.append({"path": path, **res})
            if res["confidence"] > best_conf:
                best_conf = res["confidence"]
                best_result = res

        # If no images found the object, return a "not detected" result
        if best_result is None:
            best_result = {
                "object_detected": False,
                "confidence": 0.0,
                "box": None,
                "label": "unknown",
                "should_escalate": True,
            }

        return {
            **best_result,
            "valid_image_count": len(image_paths),
            "results_per_image": results,
        }


# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pathlib

    repo_root = pathlib.Path(__file__).parent.parent.parent
    sample_img = str(repo_root / "dataset/images/sample/case_001/img_1.jpg")

    detector = DamageDetector()
    res = detector.detect(sample_img, "car")
    print("Single detection result:")
    for k, v in res.items():
        print(f"  {k}: {v}")

    res2 = detector.detect_all_images([sample_img], "car")
    print("\nMulti-image result:")
    print(f"  object_detected: {res2['object_detected']}")
    print(f"  confidence: {res2['confidence']}")
    print(f"  should_escalate: {res2['should_escalate']}")
