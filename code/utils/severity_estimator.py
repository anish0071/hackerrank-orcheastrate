"""
utils/severity_estimator.py
Phase 6: Estimate damage severity from YOLO bounding box and claim context.

Uses a rules-based approach (no heavy ML model required) to classify
severity as: none, low, medium, high, or unknown.

Rules:
  - Bounding box area relative to image area → size proxy
  - Issue type keywords → severity hints
  - Confidence score → certainty modifier
"""

import logging

logger = logging.getLogger(__name__)

# Severity thresholds based on bounding box occupancy (as % of image area)
SMALL_DAMAGE_THRESHOLD = 0.05    # < 5% of image → low
MEDIUM_DAMAGE_THRESHOLD = 0.20   # 5%–20% of image → medium
# > 20% of image → high

# Issue type severity hints
ISSUE_SEVERITY_MAP = {
    "dent": "medium",
    "scratch": "low",
    "crack": "medium",
    "broken_part": "high",
    "crushed_packaging": "medium",
    "torn_packaging": "low",
    "water_damage": "medium",
    "stain": "low",
    "none": "none",
    "unknown": "unknown",
}


class SeverityEstimator:
    """
    Estimates damage severity based on:
      1. Bounding box size (from YOLO detection)
      2. Issue type from claim analysis
      3. Claim status (contradicted → none)
    """

    def estimate_severity(
        self,
        issue_type: str,
        claim_status: str,
        yolo_result: dict = None,
        qwen_severity: str = None,
    ) -> str:
        """
        Estimate the severity of damage for a claim.

        Args:
            issue_type: Detected issue type string.
            claim_status: 'supported', 'contradicted', or 'not_enough_information'.
            yolo_result: Dict from DamageDetector with 'box' key (optional).
            qwen_severity: Severity string from Qwen analysis (if available).

        Returns:
            Severity string: 'none', 'low', 'medium', 'high', or 'unknown'.
        """
        # If claim is contradicted, severity is none
        if claim_status == "contradicted":
            return "none"

        # If claim has no information, severity is unknown
        if claim_status == "not_enough_information":
            return "unknown"

        # If Qwen already provided a severity estimate, use it (most informed)
        if qwen_severity and qwen_severity in ("none", "low", "medium", "high"):
            return qwen_severity

        # Try to estimate from bounding box size
        bbox_severity = self._estimate_from_bbox(yolo_result)
        if bbox_severity:
            return bbox_severity

        # Fall back to issue type hint
        return ISSUE_SEVERITY_MAP.get(issue_type, "medium")

    def _estimate_from_bbox(self, yolo_result: dict) -> str:
        """
        Estimate severity from the YOLO bounding box area ratio.

        Args:
            yolo_result: Dict with 'box' [x1,y1,x2,y2] and optionally image shape.

        Returns:
            Severity string or None if box not available.
        """
        if not yolo_result:
            return None

        box = yolo_result.get("box")
        if not box:
            return None

        try:
            x1, y1, x2, y2 = box
            box_area = (x2 - x1) * (y2 - y1)
            # We don't have total image area easily here,
            # so use box area as a proxy (assumes ~1000x750 typical image)
            image_area_estimate = 750000  # 1000 * 750
            ratio = box_area / image_area_estimate

            if ratio < SMALL_DAMAGE_THRESHOLD:
                return "low"
            elif ratio < MEDIUM_DAMAGE_THRESHOLD:
                return "medium"
            else:
                return "high"
        except (TypeError, ValueError, ZeroDivisionError):
            return None


# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    estimator = SeverityEstimator()

    # Test 1: Contradicted claim
    sev = estimator.estimate_severity("dent", "contradicted")
    print(f"Contradicted: {sev}")  # Expected: none

    # Test 2: Supported with YOLO box
    yolo = {"box": [100, 100, 300, 250], "confidence": 0.85}
    sev = estimator.estimate_severity("dent", "supported", yolo_result=yolo)
    print(f"Supported (small box): {sev}")  # Expected: low or medium

    # Test 3: Qwen-provided severity
    sev = estimator.estimate_severity("crack", "supported", qwen_severity="high")
    print(f"Qwen severity=high: {sev}")  # Expected: high

    # Test 4: Unknown issue type
    sev = estimator.estimate_severity("unknown", "not_enough_information")
    print(f"Not enough info: {sev}")  # Expected: unknown
