"""Compare trained models through evaluation metrics and visualisations."""
from pathlib import Path # Manage file paths and create direct
import pandas as pd # Organise eval results and hyperparam into DF and export as CSV 
import matplotlib.pyplot as plt # Manage and close eval visualisations
import numpy as np #Num operations
import joblib # Load prev trained models
from src.preprocessing import DataPreprocessor # Data prep, split and preprocess
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay # Generate curves to compare TP vs FP and precision recall results


class ModelComparison:
    """Compare model performance, tuning results and storage requirements."""
    
    def __init__(self, output_path=None, config_path="config/config.yaml"):
        """Initialise comparison settings and output directories."""
        
        # Load shared preprocessing and comparison configuration
        self.processor = DataPreprocessor(config_path)
        self.config = self.processor.config
        self.comparison_config = self.config["model_comparison"]

        # Use a custom output path if provided, otherwise use the configuration
        self.output_path = Path(
            output_path if output_path is not None
            else self.comparison_config["output_dir"]
        )

        # Retrieve saved model and processed dataset paths
        self.model_dir = Path(self.comparison_config["model_dir"])
        self.processed_test_path = Path(
            self.comparison_config["processed_test_path"]
        )

        # Create a dedicated directory for comparison outputs
        self.comparison_dir = self.output_path / "model_comparison"
        self.comparison_dir.mkdir(parents=True, exist_ok=True)

        # Initialise results and load model-specific settings
        self.results = None
        self.models = self.comparison_config["models"]

        # Define shared metrics and display labels
        self.metrics = {
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC-AUC",
            "average_precision": "Average Precision"
        }

    def save_figure(self, fig, filename):
        """Save figures using consistent formatting and resolution."""

        # Adjust spacing to prevent overlapping chart elements in saved graph
        fig.tight_layout()

        fig.savefig(
            self.comparison_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        # Release plotting resources after saving
        plt.close(fig)

    def load_results(self):
        """Load and combine evaluation metrics from all models."""

        results = [] # Create an empty list to store individual model results 

        # Collect saved test metrics from each model directory
        for file in sorted(self.output_path.glob("*/test_metrics.csv")): # search for files & folders that match a specified pattern
            df = pd.read_csv(file)
            results.append(df)

            print(f"Loaded results: {file.parent.name}")

        # Prevent comparison when no evaluation results are available
        if not results:
            raise FileNotFoundError("No model evaluation results found.")

        # Combine individual model results into a single DataFrame
        self.results = pd.concat(results, ignore_index=True) # combines all the model result DataFrames into one big DataFrame and stores in self.results

        print("\n--- Combined Model Results ---")
        print(self.results.to_string(index=False))

        return self.results

    def save_results(self):
        """Save the combined model evaluation metrics."""

        # Load results if they have not already been loaded
        if self.results is None:
            self.load_results()

        file_path = self.comparison_dir / "combined_metrics.csv"

        self.results.to_csv(file_path, index=False)

        print(f"\nCombined metrics saved to: {file_path}")

    def plot_metrics_comparison(self):
        """Generate a grouped bar chart comparing model performance."""

        if self.results is None:
            self.load_results()

        # Retrieve metric column names and display labels
        metrics = list(self.metrics.keys())
        labels = list(self.metrics.values())

        # Adjust bar width based on the number of models
        x = np.arange(len(metrics))
        width = 0.8 / len(self.results)

        fig, ax = plt.subplots(figsize=(14, 7))

        # Position each model's bars side by side for comparison
        for i, (_, row) in enumerate(self.results.iterrows()):
            offset = (i - (len(self.results) - 1) / 2) * width

            bars = ax.bar(
                x + offset,
                row[metrics].astype(float),
                width,
                label=row["model"]
            )

            ax.bar_label(bars, fmt="%.4f", fontsize=8, rotation=90)

        # Configure chart labels, legend and formatting
        ax.set_title("Machine Learning Model Performance Comparison")
        ax.set_ylabel("Score")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.15)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        self.save_figure(fig, "metrics_comparison.png")

        print("Model comparison chart saved successfully.")

    def plot_tuning_comparison(self):
        """Compare baseline and tuned validation F1-scores."""

        results = []

        # Retrieve saved validation results from each model directory
        for file in sorted(
            self.output_path.glob("*/validation_comparison.csv")
        ):
            df = pd.read_csv(file)

            # Use F1-score to compare performance on imbalanced data
            f1 = df[df["metric"] == "f1"]

            if f1.empty:
                continue

            # Extract baseline and tuned validation F1-scores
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

        # Display baseline and tuned scores side by side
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

        # Configure chart labels and formatting
        ax.set_title("Baseline vs Tuned Validation F1-score")
        ax.set_ylabel("F1-score")
        ax.set_xticks(x)
        ax.set_xticklabels(comparison["model"], rotation=15)
        ax.set_ylim(0, 1.1)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        self.save_figure(fig, "tuning_comparison.png")

        # Export numerical results for further analysis
        comparison.to_csv(
            self.comparison_dir / "tuning_comparison.csv",
            index=False
        )

        print("Tuning comparison saved successfully.")

    def load_predictions(self):
        """Generate test probabilities from saved models without retraining."""

        # Retrieve test data before fitted preprocessing
        _, X_test, _, y_test = self.processor.prepare_raw_data()

        # Load the separately preprocessed test dataset
        processed_test = pd.read_csv(self.processed_test_path)

        # Verify that both datasets have matching target label sequences
        if not np.array_equal(
            y_test.to_numpy(),
            processed_test["maintenance_required"].to_numpy()
        ):
            raise ValueError("Test target labels do not match.")

        # Support models with internal and external preprocessing
        datasets = {
            "raw": X_test,
            "processed": processed_test
        }

        predictions = {}

        for name, settings in self.models.items():

            # Load the existing trained model from disk
            model = joblib.load(
                self.model_dir / settings["filename"]
            )

            # Select the input format required by the model
            data = datasets[settings["data_type"]]

            # Match the feature names and order used during training
            features = list(model.feature_names_in_)
            X = data[features]

            # Identify the positive maintenance class
            positive_index = list(model.classes_).index(1)

            # Extract maintenance probabilities for ROC and PR comparisons
            predictions[name] = model.predict_proba(X)[:, positive_index]

            print(f"Predictions generated: {name}")

        return y_test, predictions

    def plot_roc_comparison(self, y_test, predictions):
        """Compare ROC curves across all trained models."""

        fig, ax = plt.subplots(figsize=(9, 7))

        # Plot ROC curves using each model's predicted probabilities
        for name, y_prob in predictions.items():
            display = RocCurveDisplay.from_predictions(
                y_test,
                y_prob,
                name=name,
                ax=ax
            )

            # Display the ROC-AUC score for each model
            display.line_.set_label(
                f"{name} (AUC = {display.roc_auc:.4f})"
            )

        # Add a random classifier reference line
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

        self.save_figure(fig, "roc_comparison.png")

        print("ROC comparison saved successfully.")

    def plot_pr_comparison(self, y_test, predictions):
        """Compare precision-recall curves across all trained models."""

        fig, ax = plt.subplots(figsize=(9, 7))

        # Compare precision and recall across classification thresholds
        for name, y_prob in predictions.items():
            display = PrecisionRecallDisplay.from_predictions(
                y_test,
                y_prob,
                name=name,
                ax=ax
            )

            # Display the average precision score for each model
            display.line_.set_label(
                f"{name} (AP = {display.average_precision:.4f})"
            )

        # Use the positive class proportion as the baseline precision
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

        self.save_figure(fig, "pr_comparison.png")

        print("Precision-Recall comparison saved successfully.")

    def plot_model_size_comparison(self):
        """Compare the storage sizes of saved model artifacts."""

        results = []

        # Retrieve the file size of each saved model
        for name, settings in self.models.items():
            path = self.model_dir / settings["filename"]
            size_bytes = path.stat().st_size

            # Convert file sizes into standard binary storage units
            results.append({
                "model": name,
                "size_bytes": size_bytes,
                "size_kib": size_bytes / 1024,
                "size_mib": size_bytes / (1024 ** 2)
            })

        # Arrange models from smallest to largest
        comparison = pd.DataFrame(results)
        comparison = comparison.sort_values("size_kib")

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.bar(
            comparison["model"],
            comparison["size_kib"]
        )

        ax.bar_label(bars, fmt="%.2f", padding=5)

        # Use a logarithmic scale to display large differences in model size
        ax.set_yscale("log")
        ax.set_title("Saved Model Size Comparison")
        ax.set_ylabel("Model Size (KiB, Log Scale)")
        ax.tick_params(axis="x", rotation=15)

        # Adjust axis limits dynamically based on model sizes
        ax.set_ylim(
            comparison["size_kib"].min() / 2,
            comparison["size_kib"].max() * 3
        )
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        self.save_figure(fig, "model_size_comparison.png")

        # Export model sizes for subsequent performance comparisons
        comparison.to_csv(
            self.comparison_dir / "model_size_comparison.csv",
            index=False
        )

        print("Model size comparison saved successfully.")

    def print_summary(self):
        """Print a formatted model performance summary."""

        if self.results is None:
            self.load_results()

        # Copy results to preserve the original numerical values
        summary = self.results.copy()

        # Rename metric columns for readability
        summary = summary.rename(columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC-AUC",
            "average_precision": "AP"
        })

        # Display selected metrics as percentages
        for column in ["Accuracy", "Precision", "Recall"]:
            summary[column] = summary[column].map(
                lambda x: f"{x:.2%}"
            )

        # Display remaining metrics to four decimal places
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

        print("\n" + "=" * 100)
        print("BEST MODEL BY METRIC".center(100))
        print("=" * 100)

        for metric, label in self.metrics.items():

            # Identify the highest score for the current metric
            best_score = self.results[metric].max()

            # Include all models sharing the highest score
            best_models = self.results.loc[
                self.results[metric] == best_score,
                "model"
            ].tolist()

            model_names = ", ".join(best_models)

            print(f"{label:<20}: {model_names} ({best_score:.4f})")

        print("=" * 100)

    def plot_confusion_matrix_comparison(self):
        """Combine existing confusion matrices into one figure."""

        # Create a 2x2 layout for the four trained models
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # Retrieve saved confusion matrices from model output directories
        for ax, settings in zip(axes.flat, self.models.values()):
            image_path = (
                self.output_path / settings["folder"] / "confusion_matrix.png"
            )

            # Reuse existing visualisations without regenerating predictions
            image = plt.imread(image_path)

            ax.imshow(image)
            ax.axis("off")

        fig.suptitle(
            "Confusion Matrix Comparison",
            fontsize=18
        )

        self.save_figure(fig, "confusion_matrix_comparison.png")

        print("Confusion matrix comparison saved successfully.")

    def plot_performance_size_comparison(self):
        """Compare model performance against saved artifact size."""

        if self.results is None:
            self.load_results()

        # Retrieve previously calculated model sizes
        sizes = pd.read_csv(
            self.comparison_dir / "model_size_comparison.csv"
        )

        # Combine performance metrics and storage sizes by model name
        comparison = self.results.merge(sizes, on="model")

        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot each model's F1-score against its storage size
        for _, row in comparison.iterrows():

            ax.scatter(
                row["size_kib"],
                row["f1_score"],
                s=120,
                label=row["model"]
            )

            # Label each point with its model name
            ax.annotate(
                row["model"],
                (row["size_kib"], row["f1_score"]),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

        # Use logarithmic scaling for differences in storage size
        ax.set_xscale("log")
        ax.set_title("Model Performance vs Model Size")
        ax.set_xlabel("Model Size (KiB, Log Scale)")
        ax.set_ylabel("F1-Score")

        # Highlight small performance differences within valid F1-score bounds
        ax.set_ylim(
            max(0, comparison["f1_score"].min() - 0.005),
            min(1, comparison["f1_score"].max() + 0.005)
        )

        # Adjust horizontal limits based on model sizes
        ax.set_xlim(
            comparison["size_kib"].min() / 2,
            comparison["size_kib"].max() * 3
        )
        ax.grid(linestyle="--", alpha=0.3)

        self.save_figure(fig, "performance_size_comparison.png")

        print("Performance vs model size comparison saved successfully.")

    def generate_summary_report(self):
        """Generate a Markdown report of model comparison results."""

        if self.results is None:
            self.load_results()

        # Load model sizes and combine them with evaluation metrics
        sizes = pd.read_csv(
            self.comparison_dir / "model_size_comparison.csv"
        )

        comparison = self.results.merge(sizes, on="model")

        # Initialise the Markdown report and performance table
        lines = [
            "# Model Comparison Summary",
            "",
            "## Test Performance",
            "",
            "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | AP | Size (KiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"
        ]

        # Format each model's results as a Markdown table row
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

        # Map report headings to generated visualisation files
        graphs = {
            "Performance Comparison": "metrics_comparison.png",
            "Hyperparameter Tuning": "tuning_comparison.png",
            "ROC Curves": "roc_comparison.png",
            "Precision-Recall Curves": "pr_comparison.png",
            "Confusion Matrices": "confusion_matrix_comparison.png",
            "Model Sizes": "model_size_comparison.png",
            "Performance vs Model Size": "performance_size_comparison.png"
        }

        # Embed visualisations using relative file paths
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

        # Export the complete report as a Markdown file
        report_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        print("Markdown summary report saved successfully.")

# Execute the comparison workflow only when run as the main module
if __name__ == "__main__":
    comparison = ModelComparison()
    
    # Load evaluation results and generate performance comparisons
    comparison.load_results()
    comparison.save_results()
    comparison.plot_metrics_comparison()
    comparison.plot_tuning_comparison()

    # Generate test probabilities without retraining models
    y_test, predictions = comparison.load_predictions()

    # Generate threshold-based evaluation curves
    comparison.plot_roc_comparison(y_test, predictions)
    comparison.plot_pr_comparison(y_test, predictions)

    # Compare model storage requirements and performance
    comparison.plot_model_size_comparison()
    comparison.plot_performance_size_comparison()

    # Combine existing confusion matrices
    comparison.plot_confusion_matrix_comparison()

    # Display and export the final comparison summary
    comparison.print_summary()
    comparison.print_best_models()
    comparison.generate_summary_report()
