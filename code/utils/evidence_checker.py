"""
utils/evidence_checker.py
Guardrails: validates evidence requirements against the claims.

Reads dataset/evidence_requirements.csv and checks:
  - Whether the claimed object is visible
  - Whether the right number and type of images is provided
  - Risk flags from user_history.csv
"""

import os
import logging
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)

# Default relative path to evidence_requirements.csv
DEFAULT_REQUIREMENTS_PATH = Path(__file__).parent.parent.parent / "dataset" / "evidence_requirements.csv"
DEFAULT_USER_HISTORY_PATH = Path(__file__).parent.parent.parent / "dataset" / "user_history.csv"


class EvidenceChecker:
    """
    Validates evidence requirements for insurance claims.
    Uses both the evidence_requirements.csv and user_history.csv.
    """

    def __init__(
        self,
        requirements_path: str = None,
        user_history_path: str = None,
    ):
        """
        Load evidence requirements and user history tables.

        Args:
            requirements_path: Path to evidence_requirements.csv.
            user_history_path: Path to user_history.csv.
        """
        req_path = requirements_path or str(DEFAULT_REQUIREMENTS_PATH)
        hist_path = user_history_path or str(DEFAULT_USER_HISTORY_PATH)

        try:
            self.requirements = pd.read_csv(req_path)
        except FileNotFoundError:
            logger.warning(f"evidence_requirements.csv not found at {req_path}")
            self.requirements = pd.DataFrame()

        try:
            self.user_history = pd.read_csv(hist_path)
        except FileNotFoundError:
            logger.warning(f"user_history.csv not found at {hist_path}")
            self.user_history = pd.DataFrame()

        # Index user history by user_id for fast lookup
        if not self.user_history.empty:
            self.user_history = self.user_history.set_index("user_id")

    def get_user_flags(self, user_id: str) -> list:
        """
        Retrieve risk flags for a given user from user_history.csv.

        Args:
            user_id: The user ID string.

        Returns:
            List of flag strings, e.g. ["user_history_risk", "manual_review_required"].
        """
        if self.user_history.empty or user_id not in self.user_history.index:
            return ["none"]

        row = self.user_history.loc[user_id]
        flags_raw = str(row.get("history_flags", "none"))
        if not flags_raw or flags_raw.lower() in ("none", "nan", ""):
            return ["none"]

        flags = [f.strip() for f in flags_raw.split(";") if f.strip()]
        return flags if flags else ["none"]

    def get_requirement_text(self, claim_object: str, issue_type: str) -> str:
        """
        Look up the relevant requirement description from the requirements CSV.

        Args:
            claim_object: 'car', 'laptop', or 'package'.
            issue_type: The detected issue type.

        Returns:
            Requirement description string.
        """
        if self.requirements.empty:
            return "At least one clear image of the claimed object part is required."

        # Try to find a specific match first, then fall back to general
        for _, row in self.requirements.iterrows():
            obj = str(row.get("claim_object", "")).lower()
            applies = str(row.get("applies_to", "")).lower()
            req_text = str(row.get("minimum_image_evidence", ""))

            # Match object type and issue type keywords
            if obj == claim_object.lower():
                issue_lower = (issue_type or "").lower()
                if any(kw in applies for kw in issue_lower.split("_")):
                    return req_text

        # Fall back to general requirement
        for _, row in self.requirements.iterrows():
            if str(row.get("claim_object", "")).lower() == "all":
                if "general claim" in str(row.get("applies_to", "")).lower():
                    return str(row.get("minimum_image_evidence", ""))

        return "At least one clear image of the claimed object part is required."

    def check_evidence_met(
        self,
        user_id: str,
        claim_object: str,
        issue_type: str,
        image_paths: list,
        image_validation_result: dict,
        yolo_result: dict = None,
    ) -> dict:
        """
        Determine whether the submitted evidence meets the requirements.

        Args:
            user_id: The user ID for history lookup.
            claim_object: 'car', 'laptop', or 'package'.
            issue_type: Detected or claimed issue type.
            image_paths: List of submitted image paths.
            image_validation_result: Output from ImageProcessor.validate_all_images().
            yolo_result: Output from DamageDetector.detect_all_images() (optional).

        Returns:
            dict with:
                evidence_standard_met (bool)
                evidence_standard_met_reason (str)
                risk_flags (list)
        """
        risk_flags = []

        # 1. Check user history flags
        user_flags = self.get_user_flags(user_id)
        if user_flags != ["none"]:
            risk_flags.extend(user_flags)

        # 2. Check if at least one valid image exists
        any_valid = image_validation_result.get("any_valid", False)
        image_flags = image_validation_result.get("all_flags", ["none"])
        if image_flags != ["none"]:
            risk_flags.extend([f for f in image_flags if f not in risk_flags])

        # 3. Check if the claimed object was detected (if YOLO result available)
        object_detected = True  # Assume detected unless YOLO says otherwise
        if yolo_result is not None:
            object_detected = yolo_result.get("object_detected", False)
            if not object_detected and yolo_result.get("confidence", 0) < 0.3:
                if "damage_not_visible" not in risk_flags:
                    risk_flags.append("damage_not_visible")

        # 4. Check minimum image count
        n_images = len(image_paths)
        if n_images == 0:
            risk_flags.append("damage_not_visible")
            return {
                "evidence_standard_met": False,
                "evidence_standard_met_reason": "No images were submitted with this claim.",
                "risk_flags": list(set(risk_flags)) or ["none"],
            }

        # 5. Determine evidence standard
        requirement_text = self.get_requirement_text(claim_object, issue_type)

        if not any_valid:
            evidence_met = False
            reason = (
                f"None of the {n_images} submitted image(s) passed quality checks. "
                f"Requirement: {requirement_text}"
            )
        elif object_detected or any_valid:
            evidence_met = True
            reason = requirement_text
        else:
            evidence_met = False
            reason = (
                f"The submitted image(s) do not clearly show the claimed {claim_object}. "
                f"Requirement: {requirement_text}"
            )

        return {
            "evidence_standard_met": evidence_met,
            "evidence_standard_met_reason": reason,
            "risk_flags": list(set(risk_flags)) if risk_flags else ["none"],
        }


# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    checker = EvidenceChecker()
    print("Requirements loaded:", len(checker.requirements), "rows")
    print("User history loaded:", len(checker.user_history), "rows")

    # Test user flags
    flags = checker.get_user_flags("user_005")
    print(f"\nuser_005 flags: {flags}")

    flags2 = checker.get_user_flags("user_001")
    print(f"user_001 flags: {flags2}")

    # Test evidence check
    img_val = {"any_valid": True, "all_flags": ["none"], "valid_count": 1}
    result = checker.check_evidence_met(
        "user_001", "car", "dent",
        ["img_1.jpg"], img_val
    )
    print(f"\nEvidence check: {result}")
