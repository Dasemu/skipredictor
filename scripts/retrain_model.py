"""Model retraining script for the ski predictor.

Loads the latest processed and feature-engineered dataset, trains all
configured ML models (RandomForest, GradientBoosting, LightGBM) for each
target variable, evaluates them, and logs metrics.

Usage:
    python scripts/retrain_model.py

The trained models are persisted to ml/models/ by the training module.

Exit codes:
    0 - Training and evaluation completed successfully.
    1 - Fatal error prevented any training.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so all project packages are importable
# when this script is executed directly.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.feature_engineering import FeatureEngineer
from ml.train_model import ModelTrainer
from ml.evaluate_model import ModelEvaluator

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset path
# ---------------------------------------------------------------------------

_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_FEATURES_DATASET_PATH = _PROCESSED_DIR / "dataset_features.csv"
_DATASET_PATH = _PROCESSED_DIR / "dataset.csv"


# ---------------------------------------------------------------------------
# Retraining steps
# ---------------------------------------------------------------------------


def load_feature_dataset():
    """Load the feature-engineered dataset from disk.

    Falls back to running feature engineering on the base dataset when the
    features file does not exist yet.

    Returns
    -------
    pandas.DataFrame
        Feature-engineered dataset ready for ML training.

    Raises
    ------
    FileNotFoundError
        When neither the features dataset nor the base dataset is found.
    RuntimeError
        When feature engineering fails unexpectedly.
    """
    import pandas as pd

    if _FEATURES_DATASET_PATH.exists():
        logger.info("Loading features dataset from %s.", _FEATURES_DATASET_PATH)
        df = pd.read_csv(_FEATURES_DATASET_PATH)
        logger.info("Loaded %d rows.", len(df))
        return df

    logger.warning(
        "Features dataset not found at %s. Running feature engineering first.",
        _FEATURES_DATASET_PATH,
    )

    if not _DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Base dataset not found at {_DATASET_PATH}. "
            "Run collect_daily_data.py or pipeline/build_dataset.py first."
        )

    engineer = FeatureEngineer()
    df = engineer.run()
    logger.info("Feature engineering produced %d rows.", len(df))
    return df


def train_models(df) -> dict:
    """Train all models on the provided feature dataset.

    Parameters
    ----------
    df:
        Feature-engineered DataFrame with target columns present.

    Returns
    -------
    dict
        Mapping of target variable name to fitted model objects, as returned
        by ModelTrainer.train_all().
    """
    logger.info("Starting model training.")
    trainer = ModelTrainer()
    trained_models = trainer.train_all(df)
    logger.info(
        "Training complete. Models trained for targets: %s.",
        list(trained_models.keys()),
    )
    return trained_models


def evaluate_models(trained_models: dict, df) -> dict:
    """Evaluate trained models and log per-target metrics.

    Parameters
    ----------
    trained_models:
        Output of :func:`train_models`.
    df:
        Feature-engineered DataFrame used for evaluation (held-out split is
        managed internally by ModelEvaluator).

    Returns
    -------
    dict
        Nested dict of {target: {model_name: {metric: value}}}.
    """
    logger.info("Evaluating trained models.")
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_all(trained_models, df)

    for target, model_metrics in metrics.items():
        for model_name, scores in model_metrics.items():
            metric_str = "  ".join(f"{k}={v:.4f}" for k, v in scores.items())
            logger.info("[%s] %s -> %s", target, model_name, metric_str)

    return metrics


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> int:
    """Run the full retraining pipeline.

    Returns
    -------
    int
        Exit code: 0 on success, 1 on fatal error.
    """
    logger.info("=== Model retraining started at %s ===", datetime.utcnow().isoformat())

    try:
        df = load_feature_dataset()
    except FileNotFoundError as exc:
        logger.critical("Dataset not found: %s.", exc)
        return 1
    except Exception as exc:
        logger.critical("Failed to load dataset: %s.", exc, exc_info=True)
        return 1

    if df.empty:
        logger.critical("Dataset is empty. Cannot train models.")
        return 1

    try:
        trained_models = train_models(df)
    except Exception as exc:
        logger.critical("Training failed: %s.", exc, exc_info=True)
        return 1

    try:
        evaluate_models(trained_models, df)
    except Exception as exc:
        # Evaluation failure is non-fatal; models are already saved.
        logger.error("Evaluation failed: %s. Models were still saved.", exc, exc_info=True)

    logger.info("=== Model retraining finished successfully. ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
