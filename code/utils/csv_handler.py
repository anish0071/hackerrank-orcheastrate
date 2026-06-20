"""
utils/csv_handler.py
Phase 7: Read claims CSV and write predictions to output.csv.

Input columns (from claims.csv):
  user_id, image_paths, user_claim, claim_object, issue_type

Output columns (all 14 required):
  user_id, image_paths, user_claim, claim_object,
  evidence_standard_met, evidence_standard_met_reason,
  risk_flags, issue_type, object_part, claim_status,
  claim_status_justification, supporting_image_ids,
  valid_image, severity
"""

import logging
from pathlib import Path
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)

# Required output columns in exact order
OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


class CSVHandler:
    """
    Handles reading claim input CSVs and writing structured prediction output.
    """

    def __init__(self, dataset_root: str = None):
        """
        Args:
            dataset_root: Absolute path to the dataset/ directory.
                          Used to resolve relative image paths.
        """
        self.dataset_root = Path(dataset_root) if dataset_root else None

    def read_claims(self, csv_path: str) -> pd.DataFrame:
        """
        Read a claims CSV file and return a cleaned DataFrame.

        Args:
            csv_path: Absolute path to claims.csv or sample_claims.csv.

        Returns:
            DataFrame with at minimum: user_id, image_paths, user_claim, claim_object.
        """
        df = pd.read_csv(csv_path, dtype=str)
        df = df.fillna("")

        # Ensure required input columns exist
        required_input = ["user_id", "image_paths", "user_claim", "claim_object"]
        missing = [c for c in required_input if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        logger.info(f"Loaded {len(df)} claims from {csv_path}")
        return df

    def parse_image_paths(self, image_paths_str: str) -> List[str]:
        """
        Parse a semicolon-separated image_paths string into a list of paths.
        Resolves paths relative to dataset_root if provided.

        Args:
            image_paths_str: e.g. "images/sample/case_001/img_1.jpg"
                              or "images/sample/case_001/img_1.jpg;img_2.jpg"

        Returns:
            List of resolved absolute path strings.
        """
        if not image_paths_str or image_paths_str.strip() == "":
            return []

        raw_paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]

        if self.dataset_root:
            resolved = []
            for p in raw_paths:
                full = self.dataset_root / p
                resolved.append(str(full))
            return resolved

        return raw_paths

    def write_predictions(self, predictions: List[dict], output_path: str) -> None:
        """
        Write the list of prediction dicts to output.csv.

        Args:
            predictions: List of dicts, each containing all OUTPUT_COLUMNS.
            output_path: Absolute path for output.csv.
        """
        if not predictions:
            logger.warning("No predictions to write.")
            return

        df = pd.DataFrame(predictions)

        # Ensure all required columns are present (fill missing with empty string)
        for col in OUTPUT_COLUMNS:
            if col not in df.columns:
                df[col] = ""

        # Reorder to exact required column order
        df = df[OUTPUT_COLUMNS]

        # Convert boolean columns to lowercase string for CSV compatibility
        df["evidence_standard_met"] = df["evidence_standard_met"].apply(
            lambda x: str(x).lower() if isinstance(x, bool) else str(x).lower()
        )
        df["valid_image"] = df["valid_image"].apply(
            lambda x: str(x).lower() if isinstance(x, bool) else str(x).lower()
        )

        df.to_csv(output_path, index=False)
        logger.info(f"Written {len(df)} predictions to {output_path}")
        print(f"✓ Output written to: {output_path} ({len(df)} rows, {len(df.columns)} columns)")


# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pathlib
    repo_root = pathlib.Path(__file__).parent.parent.parent
    sample_csv = str(repo_root / "dataset" / "sample_claims.csv")
    dataset_root = str(repo_root / "dataset")

    handler = CSVHandler(dataset_root=dataset_root)
    df = handler.read_claims(sample_csv)
    print(f"Loaded {len(df)} claims. Columns: {list(df.columns)}")

    # Parse image paths for first row
    first_row = df.iloc[0]
    paths = handler.parse_image_paths(first_row["image_paths"])
    print(f"\nFirst claim image paths: {paths}")

    # Test write
    import tempfile, os
    sample_pred = [{col: "test" for col in OUTPUT_COLUMNS}]
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        tmp_path = f.name
    handler.write_predictions(sample_pred, tmp_path)
    verify = pd.read_csv(tmp_path)
    print(f"\nOutput CSV test: {len(verify)} rows, {len(verify.columns)} cols")
    print(f"Columns match: {list(verify.columns) == OUTPUT_COLUMNS}")
    os.unlink(tmp_path)
