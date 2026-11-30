

import argparse
import json
import logging
import time
from pathlib import Path

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import joblib
import pandas as pd
import yaml
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Maps the model names used in the config file to their scikit-learn classes.
MODEL_CLASSES = {"mlp": MLPClassifier}


def build_search_space(spec):
    """Convert the YAML search-space description into distributions for RandomizedSearchCV.

    Supported types:
        loguniform -> continuous values spread evenly on a log scale (good for C, learning_rate)
        int        -> whole numbers from low to high, inclusive
        choice     -> pick one value from a fixed list
    """
    space = {}
    for param, rule in spec.items():
        kind = rule["type"]
        if kind == "loguniform":
            space[param] = loguniform(rule["low"], rule["high"])
        elif kind == "int":
            space[param] = randint(rule["low"], rule["high"] + 1)
        elif kind == "choice":
            space[param] = [tuple(v) if isinstance(v, list) else v for v in rule["values"]]
        else:
            raise ValueError(f"Unknown search-space type '{kind}' for parameter '{param}'")
    return space


class ModelTrainer:
    """Train, tune, evaluate and save the models listed in the config file."""

    def __init__(self, config_path):
        """Load the YAML config and set up the output folder."""
        with open(config_path, encoding="utf-8") as file:
            self.config = yaml.safe_load(file)
        self.model_dir = Path(self.config["output"]["model_dir"])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}

    def load_data(self):
        """Load the processed train and test sets and split them into features and target.

        Row order is kept as it is in the files, because the rows are in time
        order and TimeSeriesSplit depends on that.
        """
        data_cfg = self.config["data"]
        train = pd.read_csv(data_cfg["train_path"])
        test = pd.read_csv(data_cfg["test_path"])

        target = data_cfg["target"]
        features = data_cfg["features"] or [c for c in train.columns if c != target]
        missing = [c for c in features + [target] if c not in train.columns]
        if missing:
            raise KeyError(f"Columns not found in the training data: {missing}")

        logger.info("Train rows: %d | Test rows: %d | Features: %d", len(train), len(test), len(features))
        logger.info("Positive rate - train: %.3f | test: %.3f", train[target].mean(), test[target].mean())
        return train[features], train[target], test[features], test[target]

    def build_model(self, name):
        """Create an untuned model with the fixed parameters from the config."""
        fixed = self.config["models"][name].get("fixed_params", {})
        return Pipeline([("scaler", StandardScaler()), ("model", MODEL_CLASSES[name](**fixed))])

    def tune(self, name, X_train, y_train):
        """Search for the best hyperparameters with randomized search and time-ordered CV.

        TimeSeriesSplit makes every validation fold come after its training
        fold, so the model is always scored on later data, as it would be in use.
        """
        tuning_cfg = self.config["tuning"]
        model_cfg = self.config["models"][name]
        search = RandomizedSearchCV(
            estimator=self.build_model(name),
            param_distributions={f"model__{k}": v for k, v in build_search_space(model_cfg["search_space"]).items()},
            n_iter=model_cfg["n_iter"],
            scoring=tuning_cfg["scoring"],
            cv=TimeSeriesSplit(n_splits=tuning_cfg["cv_splits"]),
            random_state=tuning_cfg["random_state"],
            n_jobs=tuning_cfg["n_jobs"],
            refit=True,
        )
        start = time.time()
        search.fit(X_train, y_train)
        logger.info("%s tuned in %.0fs | best CV %s: %.4f", name, time.time() - start,
                    tuning_cfg["scoring"], search.best_score_)
        logger.info("%s best params: %s", name, search.best_params_)
        return search

    def evaluate(self, model, X_test, y_test):
        """Score a fitted model on the test set and return the metrics as a dictionary."""
        threshold = self.config["models"]["mlp"].get("threshold", self.config["evaluation"]["threshold"])
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        return {
            "pr_auc": round(average_precision_score(y_test, proba), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "threshold": threshold,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    def train_one(self, name, X_train, y_train, X_test, y_test):
        """Fit a baseline with default settings, tune the model, and evaluate both on the test set."""
        logger.info("=== %s ===", name)
        baseline = clone(self.build_model(name)).fit(X_train, y_train)
        search = self.tune(name, X_train, y_train)

        self.results[name] = {
            "baseline_test": self.evaluate(baseline, X_test, y_test),
            "tuned_test": self.evaluate(search.best_estimator_, X_test, y_test),
            "best_cv_score": round(search.best_score_, 4),
            "best_params": search.best_params_,
        }
        joblib.dump(search.best_estimator_, self.model_dir / f"{name}.joblib")
        logger.info("%s baseline test: %s", name, self.results[name]["baseline_test"])
        logger.info("%s tuned test:    %s", name, self.results[name]["tuned_test"])

    def save_metrics(self):
        """Write all results to the metrics JSON file named in the config."""
        path = Path(self.config["output"]["metrics_file"])
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.results, file, indent=2, default=str)
        logger.info("Metrics saved to %s", path)

    def print_summary(self):
        """Print a short comparison table of baseline and tuned test results."""
        rows = []
        for name, res in self.results.items():
            for stage in ("baseline_test", "tuned_test"):
                m = res[stage]
                rows.append({"model": name, "stage": stage.replace("_test", ""), "pr_auc": m["pr_auc"],
                             "roc_auc": m["roc_auc"], "recall": m["recall"],
                             "precision": m["precision"], "f1": m["f1"]})
        print("\n" + pd.DataFrame(rows).to_string(index=False))

    def run(self):
        """Run the full process for every model in the config."""
        X_train, y_train, X_test, y_test = self.load_data()
        for name in self.config["models"]:
            self.train_one(name, X_train, y_train, X_test, y_test)
        self.save_metrics()
        self.print_summary()


def main():
    """Parse the command-line arguments and start training."""
    parser = argparse.ArgumentParser(description="Train and tune MLPClassifier.")
    parser.add_argument("--config", default="config/nn_config.yaml", help="Path to the YAML config")
    args = parser.parse_args()
    ModelTrainer(args.config).run()


if __name__ == "__main__":
    main()
