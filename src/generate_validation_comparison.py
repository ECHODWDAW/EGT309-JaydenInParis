
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import yaml

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score


ROOT = Path(__file__).resolve().parent.parent

TARGET = "maintenance_required"

MODELS = [
    {
        "name": "Neural Network",
        "key": "mlp",
        "folder": "neural_network",
        "config": "nn_config.yaml",
        "model": "mlp.joblib",
        "metrics": "nn_metrics.json",
    },
    {
        "name": "Histogram Gradient Boosting",
        "key": "hist_gradient_boosting",
        "folder": "hist_gradient_boosting",
        "config": "hgb_config.yaml",
        "model": "hist_gradient_boosting.joblib",
        "metrics": "hgb_metrics.json",
    },
]

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score, zero_division=0
    ),
    "recall": make_scorer(
        recall_score, zero_division=0
    ),
    "f1": make_scorer(
        f1_score, zero_division=0
    ),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}


def build_baseline(key, config):
    """Recreate the original baseline model."""

    fixed_params = config["models"][key].get(
        "fixed_params", {}
    )

    if key == "mlp":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(**fixed_params)),
        ])

    if key == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            **fixed_params
        )

    raise ValueError(f"Unknown model: {key}")


def generate_validation(spec, train):

    name = spec["name"]
    key = spec["key"]

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    start = time.time()

    # Load original training configuration
    with open(
        ROOT / "config" / spec["config"],
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    # Load the existing tuned model
    saved_model = joblib.load(
        ROOT / "saved_model" / spec["model"]
    )

    with open(
        ROOT / "saved_model" / spec["metrics"],
        encoding="utf-8",
    ) as file:
        results = json.load(file)[key]

    threshold = results["tuned_test"]["threshold"]

    if threshold != 0.5:
        raise ValueError(
            f"{name} uses threshold {threshold}. "
            "Custom threshold scoring is required."
        )

    # Preserve the original training features
    features = list(saved_model.feature_names_in_)

    X_train = train[features]
    y_train = train[TARGET]

    print(f"Training rows: {len(X_train)}")
    print(f"Features: {len(features)}")
    print("Cross-validation folds: 5")

    # Match teammate's chronological validation
    cv = TimeSeriesSplit(n_splits=5)

    # Recreate baseline and tuned estimators
    baseline_model = build_baseline(key, config)

    # Clone keeps hyperparameters but removes fitted weights
    tuned_model = clone(saved_model)

    # ==========================================
    # 1. BASELINE CROSS-VALIDATION
    # ==========================================

    print("\nEvaluating baseline model...")

    baseline_scores = cross_validate(
        baseline_model,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=2,
        return_train_score=True,
        error_score="raise",
        verbose=2,
    )

    print("Baseline evaluation completed.")

    # ==========================================
    # 2. TUNED CROSS-VALIDATION
    # ==========================================

    print("\nEvaluating tuned model...")

    tuned_scores = cross_validate(
        tuned_model,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=2,
        return_train_score=True,
        error_score="raise",
        verbose=2,
    )

    print("Tuned evaluation completed.")

    # ==========================================
    # 3. CREATE VALIDATION COMPARISON
    # ==========================================

    comparison = []

    for metric in SCORING:

        comparison.append({
            "metric": metric,

            "baseline_training":
                baseline_scores[
                    f"train_{metric}"
                ].mean(),

            "baseline_validation":
                baseline_scores[
                    f"test_{metric}"
                ].mean(),

            "tuned_training":
                tuned_scores[
                    f"train_{metric}"
                ].mean(),

            "tuned_validation":
                tuned_scores[
                    f"test_{metric}"
                ].mean(),
        })

    comparison_df = pd.DataFrame(comparison)

    # ==========================================
    # 4. SAVE CSV
    # ==========================================

    output_dir = ROOT / "outputs" / spec["folder"]

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / "validation_comparison.csv"
    )

    comparison_df.to_csv(
        output_path,
        index=False,
    )

    print("\nValidation Comparison:")
    print(comparison_df.to_string(index=False))

    print(f"\nSaved: {output_path}")
    print(f"Time taken: {time.time() - start:.1f}s")


def main():

    print("MODEL VALIDATION COMPARISON")

    # Only use training data
    train = pd.read_csv(
        ROOT / "data" / "processed_train.csv"
    )

    for spec in MODELS:
        generate_validation(spec, train)

    print("\nAll validation comparisons completed.")


if __name__ == "__main__":
    main()
