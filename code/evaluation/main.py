"""
evaluation/main.py
Evaluation pipeline — runs the system against sample_claims.csv
(which has ground-truth labels) and computes accuracy metrics.

Usage:
  python evaluation/main.py                  # Run pipeline + evaluate
  python evaluation/main.py --no-run         # Evaluate existing sample_output.csv
  python evaluation/main.py --predictions x  # Evaluate custom predictions CSV
"""

import sys
import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

# Ensure code/ is importable
CODE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(CODE_DIR))
import config

# ─── Columns that have ground truth in sample_claims.csv ─────────────────────
EVAL_COLUMNS = {
    "claim_status":          "Claim Status",
    "issue_type":            "Issue Type",
    "object_part":           "Object Part",
    "severity":              "Severity",
    "evidence_standard_met": "Evidence Met",
    "valid_image":           "Valid Image",
}


def load_and_merge(predictions_path: str, ground_truth_path: str) -> pd.DataFrame:
    """
    Load predictions and ground truth CSVs, merge on user_id.

    Returns:
        Merged DataFrame with _pred and _gt column suffixes.
    """
    pred_df = pd.read_csv(predictions_path, dtype=str).fillna("")
    gt_df = pd.read_csv(ground_truth_path, dtype=str).fillna("")

    merged = pd.merge(
        pred_df, gt_df,
        on="user_id",
        suffixes=("_pred", "_gt"),
        how="inner",
    )
    return merged


def _normalise(series: pd.Series) -> pd.Series:
    """Lowercase + strip whitespace; normalise boolean strings."""
    s = series.str.strip().str.lower()
    return s.replace({"1": "true", "0": "false"})


def compute_metrics(merged: pd.DataFrame) -> dict:
    """Compute per-field accuracy and overall (all fields correct) accuracy."""
    total = len(merged)
    if total == 0:
        return {"error": "No rows to evaluate"}

    results = {}
    all_correct = pd.Series([True] * total, index=merged.index)

    for col, label in EVAL_COLUMNS.items():
        pred_col = f"{col}_pred"
        gt_col   = f"{col}_gt"

        if pred_col not in merged.columns or gt_col not in merged.columns:
            results[col] = {"label": label, "accuracy": None, "note": "Column missing"}
            continue

        pred    = _normalise(merged[pred_col])
        gt      = _normalise(merged[gt_col])
        matches = pred == gt
        all_correct = all_correct & matches

        wrong = merged[~matches][["user_id", pred_col, gt_col]].head(5)
        wrong_list = [
            {
                "user_id":   row["user_id"],
                "predicted": row[pred_col],
                "expected":  row[gt_col],
            }
            for _, row in wrong.iterrows()
        ]

        results[col] = {
            "label":              label,
            "accuracy":           round(matches.sum() / total * 100, 1),
            "correct":            int(matches.sum()),
            "total":              total,
            "wrong_predictions":  wrong_list,
        }

    results["overall"] = {
        "fully_correct_rows": int(all_correct.sum()),
        "total_rows":         total,
        "overall_accuracy":   round(all_correct.sum() / total * 100, 1),
    }
    return results


def print_report(metrics: dict) -> None:
    """Pretty-print the evaluation report."""
    print(f"\n{'='*65}")
    print("  EVALUATION REPORT — Damage Claim Verification System")
    print(f"{'='*65}")

    if "error" in metrics:
        print(f"\n  ERROR: {metrics['error']}")
        return

    overall = metrics["overall"]
    print(
        f"\n  Overall Accuracy (all fields correct): "
        f"{overall['overall_accuracy']:.1f}%  "
        f"({overall['fully_correct_rows']}/{overall['total_rows']} rows)\n"
    )
    print(f"  {'Field':<30}  {'Accuracy':>9}  {'Correct':>8}  {'Total':>6}")
    print(f"  {'─'*57}")

    for col, data in metrics.items():
        if col == "overall" or not isinstance(data, dict):
            continue
        acc = data.get("accuracy")
        if acc is None:
            print(f"  {'⚠ ' + data['label']:<32}  {'N/A':>9}")
            continue
        icon = "✅" if acc >= 80 else ("⚠ " if acc >= 60 else "❌")
        print(
            f"  {icon} {data['label']:<28}  {acc:>8.1f}%  "
            f"{data['correct']:>8}  {data['total']:>6}"
        )

    print(f"\n  Wrong predictions (sample):")
    for col, data in metrics.items():
        if col == "overall" or not isinstance(data, dict):
            continue
        wrong = data.get("wrong_predictions", [])
        if wrong:
            print(f"\n  [{data['label']}]")
            for w in wrong[:3]:
                print(
                    f"    {w['user_id']}: "
                    f"predicted='{w['predicted']}' "
                    f"expected='{w['expected']}'"
                )
    print(f"\n{'='*65}\n")


def save_report(metrics: dict, output_path: str) -> None:
    """Save metrics as a JSON file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Metrics saved → {output_path}")


def run_sample_pipeline() -> str:
    """Run main.py --test to generate sample_output.csv, return its path."""
    main_script = str(CODE_DIR / "main.py")
    print("⏳ Running pipeline on sample_claims.csv ...\n")
    ret = subprocess.run([sys.executable, main_script, "--test"])
    if ret.returncode != 0:
        raise RuntimeError(f"Pipeline exited with code {ret.returncode}")
    return str(config.SAMPLE_OUTPUT_CSV)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate claim verification predictions vs sample ground truth."
    )
    parser.add_argument(
        "--predictions", type=str, default=None,
        help="Path to predictions CSV (skips running pipeline)",
    )
    parser.add_argument(
        "--ground-truth", type=str, default=str(config.SAMPLE_CLAIMS_CSV),
        help="Path to ground-truth CSV (default: dataset/sample_claims.csv)",
    )
    parser.add_argument(
        "--save-metrics", type=str,
        default=str(CODE_DIR / "evaluation" / "metrics.json"),
        help="Where to save the metrics JSON",
    )
    parser.add_argument(
        "--no-run", action="store_true",
        help="Skip running the pipeline; use existing sample_output.csv",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # 1. Get predictions path
    if args.predictions:
        pred_path = args.predictions
    elif args.no_run:
        pred_path = str(config.SAMPLE_OUTPUT_CSV)
    else:
        pred_path = run_sample_pipeline()

    # 2. Merge with ground truth
    print(f"📊 Evaluating: {pred_path}")
    print(f"   Ground truth: {args.ground_truth}\n")

    try:
        merged = load_and_merge(pred_path, args.ground_truth)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        sys.exit(1)

    if merged.empty:
        print("❌ No matching rows found between predictions and ground truth.")
        sys.exit(1)

    print(f"   Matched rows: {len(merged)}")

    # 3. Compute + display + save
    metrics = compute_metrics(merged)
    print_report(metrics)
    save_report(metrics, args.save_metrics)
