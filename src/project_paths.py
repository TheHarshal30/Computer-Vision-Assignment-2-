"""Centralized project paths for scripts and source modules."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
PROCESSED_DATA_DIR = DATASETS_DIR / "processed" / "data"
EXTERNAL_DATASETS_DIR = DATASETS_DIR / "external"
BACKUPS_DIR = DATASETS_DIR / "backups"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_WEIGHTS_DIR = PROJECT_ROOT / "model_weights"
CHECKPOINTS_DIR = MODEL_WEIGHTS_DIR
LOGS_DIR = ARTIFACTS_DIR / "logs"
OUTPUTS_DIR = ARTIFACTS_DIR / "outputs"
EXPERIMENT_RUNS_DIR = MODEL_WEIGHTS_DIR
PACKAGES_DIR = ARTIFACTS_DIR / "packages"

ASSETS_DIR = PROJECT_ROOT / "assets"
TEST_IMAGES_DIR = ASSETS_DIR / "test_images"
DOCS_DIR = PROJECT_ROOT / "docs"
REPORTS_DIR = PROJECT_ROOT / "reports"
SUBMISSION_DIR = PROJECT_ROOT / "submission"
