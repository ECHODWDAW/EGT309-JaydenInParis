"""Random Forest pipeline for machine maintenance prediction."""
from pathlib import Path # Manage file paths and create direct
import joblib # Save trained model pipeline for reuse without retraining
import matplotlib.pyplot as plt # Manage and close eval visualisations
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    TimeSeriesSplit,
    cross_validate,
    RandomizedSearchCV
)

from src.preprocessing import DataPreprocessor # Data prep, split and preprocess
from src.evaluation import ModelEvaluator #Eval metrics and visualisation

class RandomForestModel:
    """Train, tune, evaluate and save a Random Forest classifier."""

    def __init__(self, config_path="config/config.yaml"):
        """Initialise model settings and shared pipeline components."""

        # Load shared preprocessing and configuration
        self.processor = DataPreprocessor(config_path)
        self.config = self.processor.config

        # Load reproducibility and model-specific settings
        self.random_state = self.config["split"]["random_state"] # Retrieve random seed from split of config.yaml
        self.model_config = self.config["random_forest"] # Retrieve random_forest from config.yaml 

        # Define evaluation metrics for imbalanced classification
        self.scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "average_precision": "average_precision"
        }

        # Initialise training and evaluation attributes
        self.model = None
        self.results = None
        self.best_params = None
        self.evaluator = ModelEvaluator("Random Forest")

    def load_data(self):
        """Load chronological training and testing datasets."""

        # Load data before fitting preprocessing to prevent data leakage
        X_train, X_test, y_train, y_test = (
            self.processor.prepare_raw_data()
        )

        return X_train, X_test, y_train, y_test

    def build_model(self):
        """Build the baseline Random Forest classification pipeline."""

        # Fit preprocessing within each validation fold to prevent leakage
        self.model = Pipeline([
            ("preprocessor", self.processor.build_preprocessor()),

            # Configure the number of trees and parallel processing
            ("model", RandomForestClassifier(
                n_estimators=self.model_config["baseline_n_estimators"],
                random_state=self.random_state,
                n_jobs=self.model_config["model_n_jobs"]
            ))
        ])

        return self.model

    def create_validation_split(self):
        """Create chronological cross-validation folds."""

        # Validate on later observations to preserve chronological order
        return TimeSeriesSplit(
            n_splits=self.model_config["cv_splits"]
        )

    def evaluate_baseline(self, X_train, y_train):
        """Evaluate the baseline model using chronological validation."""

        self.build_model()

        # Evaluate the untuned model across chronological folds
        scores = cross_validate(
            self.model,
            X_train,
            y_train,
            cv=self.create_validation_split(),
            scoring=self.scoring,
            n_jobs=self.model_config["cv_n_jobs"],
            return_train_score=True
        )

        print("\n--- Baseline Random Forest Results ---")

        # Compare average training and validation scores to identify overfitting
        for metric in self.scoring:
            train_mean = scores[f"train_{metric}"].mean()
            val_mean = scores[f"test_{metric}"].mean()

            print(f"\n{metric}:")
            print(f"Training: {train_mean:.4f}")
            print(f"Validation: {val_mean:.4f}")

        return scores
        
    def tune_model(self, X_train, y_train):
        """Optimise Random Forest hyperparameters using randomised search."""

        self.build_model()

        # Load the configurable hyperparameter search space
        param_grid = self.model_config["param_grid"]

        # Randomly sample hyperparameter combinations to reduce tuning time
        search = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=param_grid,
            n_iter=self.model_config["n_iter"],
            scoring=self.model_config["scoring"],
            cv=self.create_validation_split(),
            random_state=self.random_state,
            n_jobs=self.model_config["search_n_jobs"],
            verbose=1,
            return_train_score=True,
            refit=True
        )

        # Tune using training data only to keep the test set unseen
        search.fit(X_train, y_train)

        # Store the best pipeline refitted on the full training dataset
        self.model = search.best_estimator_
        self.best_params = search.best_params_

        print("\n--- Best Hyperparameters ---")

        for param, value in self.best_params.items():
            print(f"{param}: {value}")

        print(f"\nBest Validation {self.model_config['scoring'].upper()}: {search.best_score_:.4f}")

        return search

    def compare_validation(self, X_train, y_train, baseline_scores):
        """Compare baseline and tuned model performance."""

        # Evaluate the tuned model using the same validation strategy
        tuned_scores = cross_validate(
            self.model,
            X_train,
            y_train,
            cv=self.create_validation_split(),
            scoring=self.scoring,
            n_jobs=self.model_config["cv_n_jobs"],
            return_train_score=True
        )

        print("\n--- Baseline vs Tuned Random Forest ---")

        # Measure performance changes after hyperparameter tuning
        for metric in self.scoring:
            baseline = baseline_scores[f"test_{metric}"].mean()
            tuned = tuned_scores[f"test_{metric}"].mean()
            improvement = tuned - baseline

            print(f"\n{metric}:")
            print(f"Baseline Validation: {baseline:.4f}")
            print(f"Tuned Training: {tuned_scores[f'train_{metric}'].mean():.4f}")
            print(f"Tuned Validation: {tuned:.4f}")
            print(f"Difference: {improvement:+.4f}")

        return tuned_scores

    def evaluate_test(self, X_test, y_test):
        """Evaluate the tuned model on unseen test data."""

        # Generate class predictions and positive-class probabilities
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        # Calculate final test metrics using the shared evaluator
        self.results = self.evaluator.run(
            y_test,
            y_pred,
            y_prob
        )

        return y_pred, y_prob

    def save_outputs(self, y_test, y_pred, y_prob, baseline_scores, tuned_scores):
        """Save the fitted pipeline, evaluation metrics and visualisations."""

        # Retrieve configured output and model directories
        output_dir = Path(self.model_config["output_dir"])
        model_dir = Path(self.model_config["model_dir"])

        # Create directories if they do not already exist
        output_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save final test metrics
        self.evaluator.save_results(
            output_dir / "test_metrics.csv"
        )

        # Generate evaluation visualisations
        figures = {
            "confusion_matrix": self.evaluator.plot_confusion_matrix(
                y_test, y_pred
            ),
            "roc_curve": self.evaluator.plot_roc_curve(
                y_test, y_prob
            ),
            "precision_recall_curve":
                self.evaluator.plot_precision_recall_curve(
                    y_test, y_prob
                )
        }

        # Save high-resolution figures and release plotting resources
        for name, fig in figures.items():
            fig.savefig(
                output_dir / f"{name}.png",
                dpi=300,
                bbox_inches="tight"
            )
            plt.close(fig)

        # Save best hyperparameters
        pd.DataFrame([self.best_params]).to_csv(
            output_dir / "best_hyperparameters.csv",
            index=False
        )

        # Compile mean training and validation scores for comparison
        comparison = []

        for metric in self.scoring:
            comparison.append({
                "metric": metric,
                "baseline_training":
                    baseline_scores[f"train_{metric}"].mean(),
                "baseline_validation":
                    baseline_scores[f"test_{metric}"].mean(),
                "tuned_training":
                    tuned_scores[f"train_{metric}"].mean(),
                "tuned_validation":
                    tuned_scores[f"test_{metric}"].mean()
            })

        pd.DataFrame(comparison).to_csv(
            output_dir / "validation_comparison.csv",
            index=False
        )

        # Save the complete fitted pipeline for reuse without retraining
        joblib.dump(
            self.model,
            model_dir / self.model_config["model_filename"]
        )

        print("\nRandom Forest outputs saved successfully.")

# Execute the complete workflow only when run as the main module
if __name__ == "__main__":
    random_forest = RandomForestModel()

    # Load chronological training and testing datasets
    X_train, X_test, y_train, y_test = random_forest.load_data()

    # Establish baseline performance before tuning
    baseline_scores = random_forest.evaluate_baseline(X_train, y_train)

    # Optimise model hyperparameters
    random_forest.tune_model(X_train, y_train)

    # Compare performance before and after tuning
    tuned_scores = random_forest.compare_validation(
        X_train, y_train, baseline_scores
    )

    # Evaluate the final model on unseen data
    y_pred, y_prob = random_forest.evaluate_test(X_test, y_test)

    # Export the trained pipeline and evaluation results
    random_forest.save_outputs(
        y_test, y_pred, y_prob, baseline_scores, tuned_scores
    )