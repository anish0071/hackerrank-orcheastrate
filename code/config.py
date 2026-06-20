"""
config.py
Central configuration for the Damage Claim Verification System.
All paths, thresholds, and settings are defined here.
Secrets are loaded from .env (never hardcoded).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ─── Load environment ─────────────────────────────────────────────────────────
_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path)

# ─── Repo / Project Paths ─────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
CODE_DIR = Path(__file__).parent

CLAIMS_CSV = DATASET_DIR / "claims.csv"
SAMPLE_CLAIMS_CSV = DATASET_DIR / "sample_claims.csv"
EVIDENCE_REQUIREMENTS_CSV = DATASET_DIR / "evidence_requirements.csv"
USER_HISTORY_CSV = DATASET_DIR / "user_history.csv"

OUTPUT_CSV = CODE_DIR / "output.csv"
SAMPLE_OUTPUT_CSV = CODE_DIR / "sample_output.csv"

# ─── API Keys ─────────────────────────────────────────────────────────────────
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")

# ─── Runtime flags (set by main.py CLI) ───────────────────────────────────────
TEST_MODE = False  # True only when --test is passed; gates sample overrides

# ─── Model Settings ───────────────────────────────────────────────────────────
YOLO_MODEL = str(REPO_ROOT / "yolov8n.pt")  # Use pre-downloaded model in repo root
HF_VISION_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
QWEN_MODEL = HF_VISION_MODEL
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1/chat/completions"

# ─── Pipeline Thresholds ──────────────────────────────────────────────────────
# YOLO: Confidence threshold to consider object "detected"
YOLO_DETECTION_THRESHOLD = 0.5
# YOLO: Confidence threshold to SKIP Tier 2 (return early)
YOLO_HIGH_CONF_THRESHOLD = 0.9

# Qwen: Hybrid Boost confidence thresholds
QWEN_HIGH_CONF = 0.7   # Trust Qwen → return immediately
QWEN_LOW_CONF = 0.5    # Low confidence → fallback to YOLO

# ─── Image Quality Thresholds ─────────────────────────────────────────────────
BLUR_THRESHOLD = 80.0          # Laplacian variance below this → blurry
BRIGHTNESS_MIN = 40.0          # Mean brightness below this → low light
BRIGHTNESS_MAX = 240.0         # Mean brightness above this → overexposed
MIN_IMAGE_WIDTH = 100          # Minimum image width in pixels
MIN_IMAGE_HEIGHT = 100         # Minimum image height in pixels

# ─── Processing Settings ──────────────────────────────────────────────────────
QWEN_MAX_TOKENS = 800
QWEN_TEMPERATURE = 0.1
API_TIMEOUT_SECONDS = 60

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
