
import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

MODELS = [
    {
        "name": "Neural Network",
        "folder": "neural_network",
        "model_path": "saved_model/mlp.joblib",
        "metrics_path": "saved_model/nn_metrics.json",
        "key": "mlp",
    },
    {
        "name": "Histogram Gradient Boosting",
        "folder": "hist_gradient_boosting",
        "model_path": "saved_model/hist_gradient_boosting.joblib",
        "metrics_path": "saved_model/hgb_metrics.json",
        "key": "hist_gradient_boosting",
    },
]

TARGET = "maintenance_required"


def generate_outputs(spec, test):

    name = spec["name"]
    output_dir = Path("outputs") / spec["folder"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load trained model and existing metrics
    model = joblib.load(spec["model_path"])

    with open(spec["metrics_path"], encoding="utf-8") as file:
        results = json.load(file)[spec["key"]]

    # Use the exact features used during training
    features = list(model.feature_names_in_)

    X_test = test[features]
    y_test = test[TARGET]

    threshold = results["tuned_test"]["threshold"]

    positive_index = list(model.classes_).index(1)
    y_proba = model.predict_proba(X_test)[:, positive_index]
    y_pred = (y_proba >= threshold).astype(int)

    # 1. Best hyperparameters
    pd.DataFrame([results["best_params"]]).to_csv(
        output_dir / "best_hyperparameters.csv",
        index=False,
    )

    # 2. Confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=[0, 1],
        display_labels=["No Maintenance", "Maintenance"],
        cmap="Blues",
        values_format="d",
        ax=ax,
    )

    ax.set_title(f"{name} - Confusion Matrix")

    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    # 3. Precision-recall curve
    fig, ax = plt.subplots(figsize=(7, 7))

    PrecisionRecallDisplay.from_predictions(
        y_test,
        y_proba,
        name=name,
        ax=ax,
    )

    ax.axhline(
        y=y_test.mean(),
        color="grey",
        linestyle="--",
        label="Baseline",
    )

    ax.set_title(f"{name} - Precision-Recall Curve")
    ax.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=300)
    plt.close(fig)

    # 4. ROC curve
    fig, ax = plt.subplots(figsize=(7, 7))

    RocCurveDisplay.from_predictions(
        y_test,
        y_proba,
        name=name,
        ax=ax,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        color="grey",
        linestyle="--",
    )

    ax.set_title(f"{name} - ROC Curve")
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=300)
    plt.close(fig)

    # 5. Test metrics
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "average_precision": average_precision_score(
            y_test, y_proba
        ),
    }

    pd.DataFrame([metrics]).to_csv(
        output_dir / "test_metrics.csv",
        index=False,
    )

    print(f"\n{name}")
    print(pd.DataFrame([metrics]).to_string(index=False))
    print(f"Outputs saved to: {output_dir}")


def main():
    test = pd.read_csv("data/processed_test.csv")

    for spec in MODELS:
        generate_outputs(spec, test)

    print("\nAll model outputs generated successfully.")


if __name__ == "__main__":
    main()
