from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    TimeSeriesSplit,
    cross_validate,
    RandomizedSearchCV
)

from src.preprocessing import DataPreprocessor
from src.evaluation import ModelEvaluator

class RandomForestModel:
    """Train, tune and evaluate a Random Forest classifier."""

    def __init__(self, config_path="config/config.yaml"):
        self.processor = DataPreprocessor(config_path)
        self.config = self.processor.config
        self.random_state = self.config["split"]["random_state"]

        self.model = None
        self.results = None
        self.best_params = None

    def load_data(self):
        """Load the shared dataset before fitting preprocessing."""

        X_train, X_test, y_train, y_test = (
            self.processor.prepare_raw_data()
        )

        return X_train, X_test, y_train, y_test

    def build_model(self):
        """Build the baseline Random Forest pipeline."""

        self.model = Pipeline([
            ("preprocessor", self.processor.build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=1
            ))
        ])

        return self.model

    def create_validation_split(self):
        """Create chronological cross-validation folds."""

        return TimeSeriesSplit(n_splits=5)

    def evaluate_baseline(self, X_train, y_train):
        """Evaluate the baseline model using chronological validation."""

        self.build_model()

        scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "average_precision": "average_precision"
        }

        scores = cross_validate(
            self.model,
            X_train,
            y_train,
            cv=self.create_validation_split(),
            scoring=scoring,
            n_jobs=-4,
            return_train_score=True
        )

        print("\n--- Baseline Random Forest Results ---")

        for metric in scoring:
            train_mean = scores[f"train_{metric}"].mean()
            val_mean = scores[f"test_{metric}"].mean()

            print(f"\n{metric}:")
            print(f"Training: {train_mean:.4f}")
            print(f"Validation: {val_mean:.4f}")

        return scores
        
    def tune_model(self, X_train, y_train):
        """Tune Random Forest hyperparameters."""

        self.build_model()

        param_grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10, 20, None],
            "model__min_samples_split": [2, 10, 20],
            "model__min_samples_leaf": [1, 5, 10, 20],
            "model__max_features": ["sqrt", 0.5],
            "model__class_weight": [None, "balanced"],
            "model__criterion": ["gini", "entropy"]
        }

        search = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=param_grid,
            n_iter=20,
            scoring="f1",
            cv=self.create_validation_split(),
            random_state=self.random_state,
            n_jobs=4,
            verbose=1,
            return_train_score=True,
            refit=True
        )

        search.fit(X_train, y_train)

        self.model = search.best_estimator_
        self.best_params = search.best_params_

        print("\n--- Best Hyperparameters ---")

        for param, value in self.best_params.items():
            print(f"{param}: {value}")

        print(f"\nBest Validation F1: {search.best_score_:.4f}")

        return search

    def compare_validation(self, X_train, y_train, baseline_scores):
        """Compare baseline and tuned validation performance."""

        scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "average_precision": "average_precision"
        }

        tuned_scores = cross_validate(
            self.model,
            X_train,
            y_train,
            cv=self.create_validation_split(),
            scoring=scoring,
            n_jobs=-4,
            return_train_score=True
        )

        print("\n--- Baseline vs Tuned Random Forest ---")

        for metric in scoring:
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
        """Evaluate the tuned model on unseen testing data."""

        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        evaluator = ModelEvaluator("Random Forest")

        self.results = evaluator.run(
            y_test,
            y_pred,
            y_prob
        )

        return self.results

    def save_outputs(self, X_test, y_test, baseline_scores, tuned_scores):
        """Save the trained model and evaluation outputs."""

        output_dir = Path("outputs/random_forest")
        model_dir = Path("saved_model")

        output_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        evaluator = ModelEvaluator("Random Forest")
        evaluator.evaluate(y_test, y_pred, y_prob)

        # Save final test metrics
        evaluator.save_results(
            output_dir / "test_metrics.csv"
        )

        # Save evaluation visualisations
        figures = {
            "confusion_matrix": evaluator.plot_confusion_matrix(
                y_test, y_pred
            ),
            "roc_curve": evaluator.plot_roc_curve(
                y_test, y_prob
            ),
            "precision_recall_curve":
                evaluator.plot_precision_recall_curve(
                    y_test, y_prob
                )
        }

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

        # Save baseline and tuned validation metrics
        comparison = []

        for metric in [
            "accuracy", "precision", "recall",
            "f1", "roc_auc", "average_precision"
        ]:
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

        # Save the fitted preprocessing and model pipeline
        joblib.dump(
            self.model,
            model_dir / "random_forest.joblib"
        )

        print("\nRandom Forest outputs saved successfully.")

if __name__ == "__main__":
    random_forest = RandomForestModel()

    X_train, X_test, y_train, y_test = random_forest.load_data()

    baseline_scores = random_forest.evaluate_baseline(X_train, y_train)

    tuning_results = random_forest.tune_model(X_train, y_train)

    tuned_scores = random_forest.compare_validation(
        X_train, y_train, baseline_scores
    )

    test_results = random_forest.evaluate_test(X_test, y_test)

    random_forest.save_outputs(
        X_test, y_test, baseline_scores, tuned_scores
    )