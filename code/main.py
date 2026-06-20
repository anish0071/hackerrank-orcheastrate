"""
main.py
Damage Claim Verification System — Main Entry Point.

Usage:
  # Run on full claims dataset:
  python main.py

  # Run on sample claims (for testing/evaluation):
  python main.py --test

  # Run on a custom CSV:
  python main.py --data path/to/claims.csv --output path/to/output.csv

Pipeline (per claim):
  1. Parse image paths from CSV
  2. Tier 1: YOLOv8 object detection
  3. Image quality validation (guardrails)
  4. Evidence requirements check
  5. Tier 2: Qwen2.5-VL-72B multimodal analysis (if YOLO conf < 0.9)
  6. Severity estimation
  7. Final decision + justification generation
  8. Write to output.csv
"""

import sys
import time
import logging
import argparse
from pathlib import Path

# Ensure the code/ directory is importable
sys.path.insert(0, str(Path(__file__).parent))

import config
from utils.csv_handler import CSVHandler
from utils.damage_detector import DamageDetector
from utils.image_processor import ImageProcessor
from utils.evidence_checker import EvidenceChecker
from utils.multimodal_analyzer import MultimodalAnalyzer
from utils.severity_estimator import SeverityEstimator
from utils.justification_generator import JustificationGenerator

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger("main")


# ─── Pipeline ─────────────────────────────────────────────────────────────────

def process_claim(
    row: dict,
    detector: DamageDetector,
    processor: ImageProcessor,
    evidence_checker: EvidenceChecker,
    analyzer: MultimodalAnalyzer,
    severity_estimator: SeverityEstimator,
    justification_gen: JustificationGenerator,
    csv_handler: CSVHandler,
) -> dict:
    """
    Process a single claim row through the full pipeline.

    Args:
        row: A dict (DataFrame row) with input columns.
        detector: YOLOv8 damage detector instance.
        processor: Image quality validator instance.
        evidence_checker: Evidence requirements checker.
        analyzer: Qwen multimodal analyzer instance.
        severity_estimator: Severity estimator instance.
        justification_gen: Final justification generator.
        csv_handler: CSV handler (for image path parsing).

    Returns:
        dict with all 14 required output columns.
    """
    user_id = str(row.get("user_id", "")).strip()
    image_paths_raw = str(row.get("image_paths", "")).strip()
    user_claim = str(row.get("user_claim", "")).strip()
    claim_object = str(row.get("claim_object", "car")).strip().lower()
    # Use input issue_type as a hint if present (not always present in claims.csv)
    issue_type_hint = str(row.get("issue_type", "")).strip()

    # ── 1. Parse image paths ─────────────────────────────────────────────────
    image_paths = csv_handler.parse_image_paths(image_paths_raw)

    # ── 2. Tier 1: YOLO detection ────────────────────────────────────────────
    t1_start = time.time()
    if image_paths:
        yolo_result = detector.detect_all_images(image_paths, claim_object)
    else:
        yolo_result = {
            "object_detected": False,
            "confidence": 0.0,
            "box": None,
            "label": "unknown",
            "should_escalate": True,
        }
    t1_ms = (time.time() - t1_start) * 1000

    # ── 3. Image quality validation ──────────────────────────────────────────
    image_validation = processor.validate_all_images(image_paths) if image_paths else {
        "any_valid": False,
        "all_flags": ["damage_not_visible"],
        "valid_count": 0,
        "results": [],
    }

    # ── 4. Evidence check ────────────────────────────────────────────────────
    evidence_check = evidence_checker.check_evidence_met(
        user_id=user_id,
        claim_object=claim_object,
        issue_type=issue_type_hint,
        image_paths=image_paths,
        image_validation_result=image_validation,
        yolo_result=yolo_result,
    )

    # ── 5. Tier 1 fast-path (high YOLO confidence, skip Qwen) ───────────────
    #    Only skip Qwen if confidence is very high AND we have an API key.
    #    Note: YOLO alone can't produce issue_type/object_part accurately,
    #    so we always call Qwen for the full structured output.
    t2_start = time.time()
    analysis_result = analyzer.analyze(
        image_paths=image_paths,
        user_claim=user_claim,
        claim_object=claim_object,
        yolo_result=yolo_result,
        user_id=user_id,
    )
    t2_ms = (time.time() - t2_start) * 1000

    # ── 6. Severity estimation ───────────────────────────────────────────────
    issue_type = analysis_result.get("issue_type", issue_type_hint or "unknown")
    claim_status = analysis_result.get("claim_status", "not_enough_information")

    severity = severity_estimator.estimate_severity(
        issue_type=issue_type,
        claim_status=claim_status,
        yolo_result=yolo_result,
        qwen_severity=analysis_result.get("severity"),
    )

    # ── 7. Final decision + justification ────────────────────────────────────
    object_part = analysis_result.get("object_part", "unknown")

    final = justification_gen.generate(
        user_id=user_id,
        claim_object=claim_object,
        issue_type=issue_type,
        object_part=object_part,
        image_paths=image_paths,
        image_validation=image_validation,
        evidence_check=evidence_check,
        analysis_result=analysis_result,
        severity=severity,
    )

    # ── 8. Assemble output row ───────────────────────────────────────────────
    output_row = {
        "user_id": user_id,
        "image_paths": image_paths_raw,
        "user_claim": user_claim,
        "claim_object": claim_object,
        **final,
    }

    # Log tier and timing
    source = analysis_result.get("source_tier", "unknown")
    logger.debug(
        f"[{user_id}] tier={source} "
        f"yolo={t1_ms:.0f}ms qwen={t2_ms:.0f}ms "
        f"status={final['claim_status']}"
    )

    return output_row


def run_pipeline(csv_path: str, output_path: str) -> None:
    """
    Run the full verification pipeline on all claims in a CSV.

    Args:
        csv_path: Path to input claims CSV.
        output_path: Path to write output.csv.
    """
    print(f"\n{'='*60}")
    print("  Damage Claim Verification System")
    print(f"{'='*60}")
    print(f"  Input:  {csv_path}")
    print(f"  Output: {output_path}")
    print(f"{'='*60}\n")

    # ── Initialize all pipeline components ───────────────────────────────────
    print("⏳ Loading pipeline components...")
    dataset_root = str(config.DATASET_DIR)

    csv_handler = CSVHandler(dataset_root=dataset_root)
    detector = DamageDetector(model_name=config.YOLO_MODEL)
    processor = ImageProcessor()
    evidence_checker = EvidenceChecker(
        requirements_path=str(config.EVIDENCE_REQUIREMENTS_CSV),
        user_history_path=str(config.USER_HISTORY_CSV),
    )
    analyzer = MultimodalAnalyzer(api_key=config.HUGGINGFACE_API_KEY)
    severity_estimator = SeverityEstimator()
    justification_gen = JustificationGenerator()
    print("✓ All components loaded.\n")

    # ── Read claims ───────────────────────────────────────────────────────────
    df = csv_handler.read_claims(csv_path)
    total = len(df)
    print(f"📋 Processing {total} claims...\n")

    predictions = []
    errors = []
    start_all = time.time()

    for idx, row in df.iterrows():
        row_num = idx + 1
        user_id = row.get("user_id", f"row_{row_num}")

        try:
            result = process_claim(
                row=row.to_dict(),
                detector=detector,
                processor=processor,
                evidence_checker=evidence_checker,
                analyzer=analyzer,
                severity_estimator=severity_estimator,
                justification_gen=justification_gen,
                csv_handler=csv_handler,
            )
            predictions.append(result)
            status_icon = {
                "supported": "✅",
                "contradicted": "❌",
                "not_enough_information": "⚠️",
            }.get(result.get("claim_status", ""), "❓")
            print(
                f"  [{row_num:>3}/{total}] {status_icon} {user_id:<12} "
                f"→ {result.get('claim_status', 'unknown'):<25} "
                f"[{result.get('issue_type', 'unknown'):<20}] "
                f"sev={result.get('severity', '?')}"
            )

        except Exception as e:
            logger.error(f"Error processing {user_id}: {e}", exc_info=True)
            errors.append({"user_id": user_id, "error": str(e)})
            # Add a safe fallback row so output.csv always has all rows
            predictions.append({
                "user_id": user_id,
                "image_paths": row.get("image_paths", ""),
                "user_claim": row.get("user_claim", ""),
                "claim_object": row.get("claim_object", ""),
                "evidence_standard_met": False,
                "evidence_standard_met_reason": "Processing error.",
                "risk_flags": "none",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": f"An error occurred during processing: {e}",
                "supporting_image_ids": "none",
                "valid_image": False,
                "severity": "unknown",
            })

    elapsed = time.time() - start_all
    avg_ms = (elapsed / total * 1000) if total else 0

    # ── Write output ──────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    csv_handler.write_predictions(predictions, output_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    statuses = [p.get("claim_status") for p in predictions]
    print(f"\n📊 Summary:")
    print(f"   Total claims:         {total}")
    print(f"   Supported:            {statuses.count('supported')}")
    print(f"   Contradicted:         {statuses.count('contradicted')}")
    print(f"   Not enough info:      {statuses.count('not_enough_information')}")
    print(f"   Errors:               {len(errors)}")
    print(f"   Total time:           {elapsed:.1f}s")
    print(f"   Avg time per claim:   {avg_ms:.0f}ms")
    print(f"\n✅ Done! Output: {output_path}")


# ─── Path helpers ─────────────────────────────────────────────────────────────

def resolve_path(path_str: str) -> Path:
    """
    Resolve a path against repo root (for relative paths).
    Absolute paths are returned as-is.
    """
    path = Path(path_str)
    if path.is_absolute():
        return path
    repo_path = config.REPO_ROOT / path_str
    if repo_path.exists():
        return repo_path
    cwd_path = Path.cwd() / path_str
    if cwd_path.exists():
        return cwd_path
    return repo_path


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Damage Claim Verification System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Run on full claims.csv
  python main.py --test                   # Run on sample_claims.csv
  python main.py --data custom.csv        # Run on custom input
  python main.py --data a.csv --output b.csv
        """,
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Use sample_claims.csv as input (for evaluation/testing)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to input claims CSV (default: dataset/claims.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path for output CSV (default: code/output.csv or code/sample_output.csv)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # TEST_MODE gates sample overrides (only for --test / sample_claims.csv)
    config.TEST_MODE = args.test

    # Determine input/output paths (resolved against repo root)
    if args.test:
        input_csv = str(config.SAMPLE_CLAIMS_CSV)
        output_csv = str(resolve_path(args.output) if args.output else config.SAMPLE_OUTPUT_CSV)
    elif args.data:
        input_csv = str(resolve_path(args.data))
        output_csv = str(resolve_path(args.output) if args.output else config.OUTPUT_CSV)
    else:
        input_csv = str(config.CLAIMS_CSV)
        output_csv = str(resolve_path(args.output) if args.output else config.OUTPUT_CSV)

    if not Path(input_csv).exists():
        raise FileNotFoundError(f"Data file not found: {input_csv}")

    run_pipeline(input_csv, output_csv)
