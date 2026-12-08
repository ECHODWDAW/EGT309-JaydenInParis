from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import joblib

from src.preprocessing import DataPreprocessor
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay

class ModelComparison:

    def __init__(self, output_path="outputs"):
        self.output_path = Path(output_path)
        self.comparison_dir = self.output_path / "model_comparison"

        self.comparison_dir.mkdir(parents=True, exist_ok=True)

        self.results = None

    def load_results(self):
        """Load and combine evaluation metrics from all models."""

        results = []

        for file in sorted(self.output_path.glob("*/test_metrics.csv")):
            df = pd.read_csv(file)
            results.append(df)

            print(f"Loaded results: {file.parent.name}")

        if not results:
            raise FileNotFoundError("No model evaluation results found.")

        self.results = pd.concat(results, ignore_index=True)

        print("\n--- Combined Model Results ---")
        print(self.results.to_string(index=False))

        return self.results

    def save_results(self):
        """Save the combined model evaluation metrics."""

        if self.results is None:
            self.load_results()

        file_path = self.comparison_dir / "combined_metrics.csv"

        self.results.to_csv(file_path, index=False)

        print(f"\nCombined metrics saved to: {file_path}")

    def plot_metrics_comparison(self):
        """Generate a grouped bar chart comparing model performance."""

        if self.results is None:
            self.load_results()

        metrics = [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "average_precision"
        ]

        labels = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
            "Average Precision"
        ]

        x = np.arange(len(metrics))
        width = 0.8 / len(self.results)

        fig, ax = plt.subplots(figsize=(14, 7))

        for i, (_, row) in enumerate(self.results.iterrows()):
            offset = (i - (len(self.results) - 1) / 2) * width

            bars = ax.bar(
                x + offset,
                row[metrics].astype(float),
                width,
                label=row["model"]
            )

            ax.bar_label(bars, fmt="%.4f", fontsize=8, rotation=90)

        ax.set_title("Machine Learning Model Performance Comparison")
        ax.set_ylabel("Score")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.15)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            self.comparison_dir / "metrics_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Model comparison chart saved successfully.")

    def plot_tuning_comparison(self):
        """Compare baseline and tuned validation F1-scores."""

        results = []

        for file in sorted(
            self.output_path.glob("*/validation_comparison.csv")
        ):
            df = pd.read_csv(file)

            f1 = df[df["metric"] == "f1"]

            if f1.empty:
                continue

            results.append({
                "model": file.parent.name.replace("_", " ").title(),
                "baseline": f1["baseline_validation"].iloc[0],
                "tuned": f1["tuned_validation"].iloc[0]
            })

        if not results:
            raise ValueError("No validation F1-scores found.")

        comparison = pd.DataFrame(results)

        x = np.arange(len(comparison))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))

        baseline = ax.bar(
            x - width / 2,
            comparison["baseline"],
            width,
            label="Baseline"
        )

        tuned = ax.bar(
            x + width / 2,
            comparison["tuned"],
            width,
            label="Tuned"
        )

        ax.bar_label(baseline, fmt="%.4f")
        ax.bar_label(tuned, fmt="%.4f")

        ax.set_title("Baseline vs Tuned Validation F1-score")
        ax.set_ylabel("F1-score")
        ax.set_xticks(x)
        ax.set_xticklabels(comparison["model"], rotation=15)
        ax.set_ylim(0, 1.1)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            self.comparison_dir / "tuning_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        comparison.to_csv(
            self.comparison_dir / "tuning_comparison.csv",
            index=False
        )

        print("Tuning comparison saved successfully.")

    def load_predictions(self):
        """Generate probabilities using existing trained models."""

        processor = DataPreprocessor("config/config.yaml")

        _, X_test, _, y_test = processor.prepare_raw_data()

        processed_test = pd.read_csv("data/processed_test.csv")

        if not np.array_equal(
            y_test.to_numpy(),
            processed_test["maintenance_required"].to_numpy()
        ):
            raise ValueError("Test target labels do not match.")

        models = {
            "Decision Tree": ("decision_tree.joblib", X_test),
            "Random Forest": ("random_forest.joblib", X_test),
            "Histogram Gradient Boosting": (
                "hist_gradient_boosting.joblib", processed_test
            ),
            "Neural Network": ("mlp.joblib", processed_test)
        }

        predictions = {}

        for name, (filename, data) in models.items():

            model = joblib.load(Path("saved_model") / filename)

            features = list(model.feature_names_in_)
            X = data[features]

            positive_index = list(model.classes_).index(1)

            predictions[name] = model.predict_proba(X)[:, positive_index]

            print(f"Predictions generated: {name}")

        return y_test, predictions

    def plot_roc_comparison(self, y_test, predictions):
        """Compare ROC curves across all trained models."""

        fig, ax = plt.subplots(figsize=(9, 7))

        for name, y_prob in predictions.items():
            display = RocCurveDisplay.from_predictions(
                y_test,
                y_prob,
                name=name,
                ax=ax
            )

            display.line_.set_label(
                f"{name} (AUC = {display.roc_auc:.4f})"
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="grey",
            label="Random Classifier"
        )

        ax.set_title("ROC Curve Comparison")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            self.comparison_dir / "roc_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("ROC comparison saved successfully.")

    def plot_pr_comparison(self, y_test, predictions):
        """Compare precision-recall curves across all trained models."""

        fig, ax = plt.subplots(figsize=(9, 7))

        for name, y_prob in predictions.items():
            display = PrecisionRecallDisplay.from_predictions(
                y_test,
                y_prob,
                name=name,
                ax=ax
            )

            display.line_.set_label(
                f"{name} (AP = {display.average_precision:.4f})"
            )

        ax.axhline(
            y=y_test.mean(),
            linestyle="--",
            color="grey",
            label="Baseline"
        )

        ax.set_title("Precision-Recall Curve Comparison")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            self.comparison_dir / "pr_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Precision-Recall comparison saved successfully.")

    def plot_model_size_comparison(self):
        """Compare the storage sizes of saved model artifacts."""

        models = {
            "Decision Tree": "decision_tree.joblib",
            "Random Forest": "random_forest.joblib",
            "Histogram Gradient Boosting": "hist_gradient_boosting.joblib",
            "Neural Network": "mlp.joblib"
        }

        results = []

        for name, filename in models.items():
            path = Path("saved_model") / filename
            size_bytes = path.stat().st_size

            results.append({
                "model": name,
                "size_bytes": size_bytes,
                "size_kib": size_bytes / 1024,
                "size_mib": size_bytes / (1024 ** 2)
            })

        comparison = pd.DataFrame(results)
        comparison = comparison.sort_values("size_kib")

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.bar(
            comparison["model"],
            comparison["size_kib"]
        )

        ax.bar_label(bars, fmt="%.2f", padding=5)

        ax.set_yscale("log")
        ax.set_title("Saved Model Size Comparison")
        ax.set_ylabel("Model Size (KiB, Log Scale)")
        ax.tick_params(axis="x", rotation=15)
        ax.set_ylim(1, 200000)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            self.comparison_dir / "model_size_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        comparison.to_csv(
            self.comparison_dir / "model_size_comparison.csv",
            index=False
        )

        print("Model size comparison saved successfully.")

    def print_summary(self):
        """Print a formatted model performance summary."""

        if self.results is None:
            self.load_results()

        summary = self.results.copy()

        summary = summary.rename(columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC-AUC",
            "average_precision": "AP"
        })

        for column in ["Accuracy", "Precision", "Recall"]:
            summary[column] = summary[column].map(
                lambda x: f"{x:.2%}"
            )

        for column in ["F1-Score", "ROC-AUC", "AP"]:
            summary[column] = summary[column].map(
                lambda x: f"{x:.4f}"
            )

        print("\n" + "=" * 100)
        print("FINAL MODEL PERFORMANCE SUMMARY".center(100))
        print("=" * 100)

        print(summary.to_string(index=False))

        print("=" * 100)
    def print_best_models(self):
        """Identify the best-performing models for each metric."""

        if self.results is None:
            self.load_results()

        metrics = {
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC-AUC",
            "average_precision": "Average Precision"
        }

        print("\n" + "=" * 100)
        print("BEST MODEL BY METRIC".center(100))
        print("=" * 100)

        for metric, label in metrics.items():

            best_score = self.results[metric].max()

            best_models = self.results.loc[
                self.results[metric] == best_score,
                "model"
            ].tolist()

            model_names = ", ".join(best_models)

            print(f"{label:<20}: {model_names} ({best_score:.4f})")

        print("=" * 100)

    def plot_confusion_matrix_comparison(self):
        """Combine existing confusion matrices into one figure."""

        models = {
            "Decision Tree": "decision_tree",
            "Random Forest": "random_forest",
            "Histogram Gradient Boosting": "hist_gradient_boosting",
            "Neural Network": "neural_network"
        }

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        for ax, (name, folder) in zip(axes.flat, models.items()):

            image_path = (
                self.output_path / folder / "confusion_matrix.png"
            )

            image = plt.imread(image_path)

            ax.imshow(image)
            ax.axis("off")

        fig.suptitle(
            "Confusion Matrix Comparison",
            fontsize=18
        )

        fig.tight_layout()

        fig.savefig(
            self.comparison_dir / "confusion_matrix_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Confusion matrix comparison saved successfully.")

    def plot_performance_size_comparison(self):
        """Compare model performance against saved artifact size."""

        if self.results is None:
            self.load_results()

        sizes = pd.read_csv(
            self.comparison_dir / "model_size_comparison.csv"
        )

        comparison = self.results.merge(sizes, on="model")

        fig, ax = plt.subplots(figsize=(12, 6))

        for _, row in comparison.iterrows():

            ax.scatter(
                row["size_kib"],
                row["f1_score"],
                s=120,
                label=row["model"]
            )

            ax.annotate(
                row["model"],
                (row["size_kib"], row["f1_score"]),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

        ax.set_xscale("log")
        ax.set_title("Model Performance vs Model Size")
        ax.set_xlabel("Model Size (KiB, Log Scale)")
        ax.set_ylabel("F1-Score")
        ax.set_ylim(0.570, 0.580)
        ax.set_xlim(1, 200000)
        ax.grid(linestyle="--", alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            self.comparison_dir / "performance_size_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Performance vs model size comparison saved successfully.")

    def generate_summary_report(self):
        """Generate a Markdown report of model comparison results."""

        if self.results is None:
            self.load_results()

        sizes = pd.read_csv(
            self.comparison_dir / "model_size_comparison.csv"
        )

        comparison = self.results.merge(sizes, on="model")

        lines = [
            "# Model Comparison Summary",
            "",
            "## Test Performance",
            "",
            "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | AP | Size (KiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"
        ]

        for _, row in comparison.iterrows():
            lines.append(
                f"| {row['model']} "
                f"| {row['accuracy']:.2%} "
                f"| {row['precision']:.2%} "
                f"| {row['recall']:.2%} "
                f"| {row['f1_score']:.4f} "
                f"| {row['roc_auc']:.4f} "
                f"| {row['average_precision']:.4f} "
                f"| {row['size_kib']:,.2f} |"
            )

        lines.extend([
            "",
            "## Comparison Visualisations",
            ""
        ])

        graphs = {
            "Performance Comparison": "metrics_comparison.png",
            "Hyperparameter Tuning": "tuning_comparison.png",
            "ROC Curves": "roc_comparison.png",
            "Precision-Recall Curves": "pr_comparison.png",
            "Confusion Matrices": "confusion_matrix_comparison.png",
            "Model Sizes": "model_size_comparison.png",
            "Performance vs Model Size": "performance_size_comparison.png"
        }

        for title, filename in graphs.items():
            lines.extend([
                f"### {title}",
                "",
                f"![{title}]({filename})",
                ""
            ])

        report_path = (
            self.comparison_dir / "model_comparison_summary.md"
        )

        report_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        print("Markdown summary report saved successfully.")

if __name__ == "__main__":
    comparison = ModelComparison()

    comparison.load_results()
    comparison.save_results()
    comparison.plot_metrics_comparison()
    comparison.plot_tuning_comparison()

    y_test, predictions = comparison.load_predictions()

    comparison.plot_roc_comparison(y_test, predictions)
    comparison.plot_pr_comparison(y_test, predictions)
    comparison.plot_model_size_comparison()
    comparison.plot_performance_size_comparison()
    comparison.plot_confusion_matrix_comparison()

    comparison.print_summary()
    comparison.print_best_models()
    comparison.generate_summary_report()
