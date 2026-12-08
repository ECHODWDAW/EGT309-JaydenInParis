from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from src.preprocessing import DataPreprocessor


class FeatureImportanceAnalyzer:
    """Analyse feature importance across all four models."""

    def __init__(self, config_path="config/config.yaml"):
        self.processor = DataPreprocessor(config_path)
        self.config = self.processor.config

        comparison = self.config["model_comparison"]

        self.output_dir = Path(comparison["output_dir"])
        self.model_dir = Path(comparison["model_dir"])
        self.models = comparison["models"]

        self.target = self.config["data"]["target"]
        self.random_state = self.config["split"]["random_state"]

        self.n_repeats = 10
        self.results = {}

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self):
        """Load the appropriate test dataset for each model."""

        _, X_raw, _, y_raw = self.processor.prepare_raw_data()

        processed = pd.read_csv(
            self.config["model_comparison"]["processed_test_path"]
        )

        X_processed = processed.drop(columns=[self.target])
        y_processed = processed[self.target]

        # Check that both test sets contain matching target labels
        if not np.array_equal(
            y_raw.to_numpy(),
            y_processed.to_numpy()
        ):
            raise ValueError(
                "Raw and processed test labels do not match."
            )

        print("\n--- Test Datasets ---")
        print(f"Raw test shape: {X_raw.shape}")
        print(f"Processed test shape: {X_processed.shape}")

        return X_raw, y_raw, X_processed, y_processed

    def analyse_model(self, name, spec, X, y):
        """Calculate permutation importance for one model."""

        print(f"\n--- {name} ---")

        model = joblib.load(
            self.model_dir / spec["filename"]
        )

        # Select the exact features used during training
        if hasattr(model, "feature_names_in_"):
            features = list(model.feature_names_in_)

        elif spec["data_type"] == "processed":
            features = self.config["features"]["sensor_columns"] + [
                "temperature_missing",
                "vibration_missing"
            ]

        else:
            features = list(X.columns)

        X = X[features].copy()

        print(f"Features used: {len(features)}")

        # Calculate original model performance
        probabilities = model.predict_proba(X)[:, 1]

        baseline_score = average_precision_score(
            y, probabilities
        )

        print(f"Baseline Average Precision: {baseline_score:.4f}")
        print("Calculating permutation importance...")

        importance = permutation_importance(
            estimator=model,
            X=X,
            y=y,
            scoring="average_precision",
            n_repeats=self.n_repeats,
            random_state=self.random_state,
            n_jobs=1
        )

        results = pd.DataFrame({
            "feature": features,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std
        })

        results = results.sort_values(
            "importance_mean",
            ascending=False
        ).reset_index(drop=True)

        results.insert(
            0, "rank", range(1, len(results) + 1)
        )

        output_dir = self.output_dir / spec["folder"]
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save feature importance values
        results.to_csv(
            output_dir / "feature_importance.csv",
            index=False
        )

        self.plot_importance(
            name, results, output_dir
        )

        self.results[name] = results

        print(results.to_string(index=False))
        print(f"Outputs saved to: {output_dir}")

    def plot_importance(self, name, results, output_dir):
        """Generate an individual feature importance graph."""

        plot_data = results.sort_values(
            "importance_mean",
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(
            plot_data["feature"],
            plot_data["importance_mean"],
            xerr=plot_data["importance_std"],
            color="steelblue",
            capsize=3
        )

        ax.axvline(0, color="black", linewidth=0.8)

        ax.set_title(
            f"{name} - Permutation Feature Importance"
        )

        ax.set_xlabel(
            "Mean Decrease in Average Precision"
        )

        ax.set_ylabel("Feature")

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.3
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / "feature_importance.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    def compare_models(self):
        """Compare feature importance across all models."""

        comparison = pd.DataFrame({
            name: results.set_index("feature")["importance_mean"]
            for name, results in self.results.items()
        })

        comparison = comparison.loc[
            comparison.mean(axis=1)
            .sort_values(ascending=False)
            .index
        ]

        # Features not used by a model remain N/A
        comparison.to_csv(
            self.output_dir / "feature_importance_comparison.csv",
            na_rep="N/A",
            index_label="feature"
        )

        # Generate combined feature importance graph
        ax = comparison.iloc[::-1].plot(
            kind="barh",
            figsize=(13, 9),
            width=0.8
        )

        ax.set_title(
            "Feature Importance Comparison Across All Models"
        )

        ax.set_xlabel(
            "Mean Decrease in Average Precision"
        )

        ax.set_ylabel("Feature")

        ax.axvline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.3
        )

        ax.legend(title="Model")

        fig = ax.get_figure()

        fig.text(
            0.5,
            0.01,
            "Missing bars indicate unavailable or zero importance; "
            "refer to CSV for N/A values.",
            ha="center",
            fontsize=9
        )

        fig.tight_layout(rect=[0, 0.04, 1, 1])

        fig.savefig(
            self.output_dir / "feature_importance_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("\n--- Feature Importance Comparison ---")
        print(comparison.round(6).to_string(na_rep="N/A"))

    def run(self):
        """Execute feature importance analysis."""

        X_raw, y_raw, X_processed, y_processed = (
            self.load_data()
        )

        for name, spec in self.models.items():

            if spec["data_type"] == "raw":
                X, y = X_raw, y_raw

            elif spec["data_type"] == "processed":
                X, y = X_processed, y_processed

            else:
                raise ValueError(
                    f"Unknown data type for {name}"
                )

            self.analyse_model(name, spec, X, y)

        self.compare_models()

        print("\nAll feature importance outputs saved successfully.")


if __name__ == "__main__":
    analyzer = FeatureImportanceAnalyzer()
    analyzer.run()