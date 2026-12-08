
# Import required libraries
from pathlib import Path  # Handle file and folder paths

import matplotlib.pyplot as plt  # Generate evaluation graphs
import numpy as np              # Perform numerical calculations
import pandas as pd             # Handle data and export CSV files

# Import classification evaluation metrics from scikit-learn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)


# ==========================================================
# SHARED MODEL EVALUATION PIPELINE
# ==========================================================

class ModelEvaluator:
    """Shared evaluation pipeline for classification models."""

    def __init__(self, model_name="Model"):

        # Store the name of the machine learning model
        # Example: Logistic Regression or Random Forest
        self.model_name = model_name

        # Initialise an empty dictionary to store evaluation results
        self.results = {}

    # ======================================================
    # STEP 1: CALCULATE MODEL PERFORMANCE METRICS
    # ======================================================

    def evaluate(self, y_true, y_pred, y_prob=None):
        """Calculate classification performance metrics."""

        # y_true = Actual maintenance labels from the test dataset
        # y_pred = Predicted maintenance labels from the model
        # y_prob = Predicted probabilities of maintenance being required

        # Class 0 = No Maintenance Required
        # Class 1 = Maintenance Required

        # Store the model name and calculated evaluation metrics
        self.results = {
            "model": self.model_name,

            # ACCURACY
            # Measures the proportion of all correct predictions
            # Formula: (TP + TN) / (TP + TN + FP + FN)
            "accuracy": accuracy_score(
                y_true, y_pred
            ),

            # PRECISION
            # Measures how many predicted maintenance cases
            # actually require maintenance
            # Formula: TP / (TP + FP)
            # High precision means fewer false maintenance alarms
            "precision": precision_score(
                y_true, y_pred, zero_division=0
            ),

            # RECALL
            # Measures how many actual maintenance cases
            # were successfully detected by the model
            # Formula: TP / (TP + FN)
            # High recall means fewer missed maintenance cases
            "recall": recall_score(
                y_true, y_pred, zero_division=0
            ),

            # F1-SCORE
            # Measures the balance between precision and recall
            # Formula: 2 * (Precision * Recall) / (Precision + Recall)
            # Useful when the target classes are imbalanced
            "f1_score": f1_score(
                y_true, y_pred, zero_division=0
            ),

            # zero_division=0 returns zero when a metric
            # would otherwise involve division by zero

            # Initialise probability-based metrics as NaN
            # These metrics require prediction probabilities
            "roc_auc": np.nan,
            "average_precision": np.nan
        }

        # Check whether prediction probabilities are provided
        if y_prob is not None:

            # Ensure both target classes exist in the actual labels
            # ROC-AUC cannot be calculated with only one class
            if len(np.unique(y_true)) == 2:

                # ROC-AUC
                # Measures the model's ability to distinguish
                # between maintenance and non-maintenance cases
                # 1.0 = Perfect ranking
                # 0.5 = Random-ranking performance
                self.results["roc_auc"] = roc_auc_score(
                    y_true, y_prob
                )

                # AVERAGE PRECISION
                # Summarises precision-recall performance
                # across different classification thresholds
                # Particularly useful for imbalanced datasets
                self.results["average_precision"] = (
                    average_precision_score(y_true, y_prob)
                )

        # Return a copy of the evaluation results
        # This prevents external changes to the stored dictionary
        return self.results.copy()

    # ======================================================
    # STEP 2: DISPLAY EVALUATION RESULTS
    # ======================================================

    def print_results(self):
        """Display the calculated evaluation metrics."""

        # Ensure that model evaluation has already been performed
        if not self.results:
            raise ValueError("Evaluate a model first.")

        # Display the name of the evaluated model
        print(f"\n--- {self.model_name} Evaluation ---")

        # Loop through all stored evaluation metrics
        for metric, value in self.results.items():

            # Skip the model name because it is not a numerical metric
            if metric != "model":

                # Display each metric to four decimal places
                print(f"{metric}: {value:.4f}")

    # ======================================================
    # STEP 3: GENERATE CLASSIFICATION REPORT
    # ======================================================

    def print_classification_report(self, y_true, y_pred):
        """Display performance for each target class."""

        print("\n--- Classification Report ---")

        # Generate a detailed classification report containing:
        # - Precision
        # - Recall
        # - F1-score
        # - Support (number of actual records in each class)

        # Unlike the main binary metrics, this report displays
        # performance separately for both target classes
        print(
            classification_report(
                y_true,
                y_pred,

                # Specify the order of the two target classes
                labels=[0, 1],

                # Assign readable names to the target classes
                target_names=[
                    "No Maintenance",
                    "Maintenance Required"
                ],

                # Handle undefined metrics without warnings
                zero_division=0
            )
        )

    # ======================================================
    # STEP 4: CALCULATE CONFUSION MATRIX
    # ======================================================

    def print_confusion_matrix(self, y_true, y_pred):
        """Display the four confusion matrix outcomes."""

        # Compare actual labels against predicted labels
        # Specify both classes to maintain a 2x2 matrix
        matrix = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        )

        # Confusion matrix structure:
        #
        #                 Predicted 0    Predicted 1
        # Actual 0             TN             FP
        # Actual 1             FN             TP

        # Extract the four confusion matrix outcomes
        tn, fp, fn, tp = matrix.ravel()

        print("\n--- Confusion Matrix ---")

        # TRUE NEGATIVES
        # Correctly predicted that maintenance is not required
        print(f"True Negatives: {tn}")

        # FALSE POSITIVES
        # Incorrectly predicted that maintenance is required
        # This may result in unnecessary maintenance costs
        print(f"False Positives: {fp}")

        # FALSE NEGATIVES
        # Incorrectly predicted that maintenance is not required
        # This may result in missed maintenance opportunities
        # and potential machine breakdowns
        print(f"False Negatives: {fn}")

        # TRUE POSITIVES
        # Correctly predicted that maintenance is required
        print(f"True Positives: {tp}")

        # Return the confusion matrix for further analysis
        return matrix

    # ======================================================
    # STEP 5: GENERATE CONFUSION MATRIX VISUALISATION
    # ======================================================

    def plot_confusion_matrix(self, y_true, y_pred):
        """Generate a confusion matrix visualisation."""

        # Create a Matplotlib figure and plotting area
        # Figure size is measured in inches
        fig, ax = plt.subplots(figsize=(6, 5))

        # Generate a visual confusion matrix
        # using actual and predicted target labels
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,

            # Maintain the order of the two target classes
            labels=[0, 1],

            # Assign readable labels to the graph
            display_labels=[
                "No Maintenance",
                "Maintenance"
            ],

            # Apply a blue colour scheme
            cmap="Blues",

            # Draw the graph on the created plotting area
            ax=ax
        )

        # Add the model name to the graph title
        ax.set_title(
            f"{self.model_name} - Confusion Matrix"
        )

        # Adjust spacing to prevent overlapping graph elements
        fig.tight_layout()

        # Return the figure so teammates can display or save it
        return fig

    # ======================================================
    # STEP 6: GENERATE ROC CURVE
    # ======================================================

    def plot_roc_curve(self, y_true, y_prob):
        """Generate a ROC curve visualisation."""

        # ROC = Receiver Operating Characteristic

        # The ROC curve compares:
        # X-axis = False Positive Rate
        # Y-axis = True Positive Rate (Recall)

        # Create a figure and plotting area
        fig, ax = plt.subplots(figsize=(6, 5))

        # Generate the ROC curve using actual labels
        # and predicted positive-class probabilities
        RocCurveDisplay.from_predictions(
            y_true,
            y_prob,
            name=self.model_name,
            ax=ax
        )

        # Add a diagonal reference line representing
        # random-ranking performance (ROC-AUC = 0.5)
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="grey"
        )

        # A curve closer to the top-left corner generally
        # indicates better discrimination between classes

        # Add the model name to the graph title
        ax.set_title(
            f"{self.model_name} - ROC Curve"
        )

        # Adjust graph spacing
        fig.tight_layout()

        # Return the figure for display or saving
        return fig

    # ======================================================
    # STEP 7: GENERATE PRECISION-RECALL CURVE
    # ======================================================

    def plot_precision_recall_curve(self, y_true, y_prob):
        """Generate a precision-recall curve."""

        # The precision-recall curve compares:
        # X-axis = Recall
        # Y-axis = Precision

        # This graph is particularly useful for the maintenance
        # dataset because maintenance cases are less common
        # than non-maintenance cases

        # Create a figure and plotting area
        fig, ax = plt.subplots(figsize=(6, 5))

        # Generate the precision-recall curve using actual
        # labels and predicted positive-class probabilities
        PrecisionRecallDisplay.from_predictions(
            y_true,
            y_prob,
            name=self.model_name,
            ax=ax
        )

        # Calculate the proportion of actual positive cases
        # This represents the no-skill precision baseline

        # Example:
        # If 20% of records require maintenance,
        # the baseline precision is approximately 0.20
        baseline = np.mean(np.asarray(y_true) == 1)

        # Add a horizontal reference line for baseline precision
        ax.axhline(
            baseline,
            linestyle="--",
            color="grey",
            label="Baseline"
        )

        # Display the graph legend
        ax.legend()

        # Add the model name to the graph title
        ax.set_title(
            f"{self.model_name} - Precision-Recall Curve"
        )

        # Adjust graph spacing
        fig.tight_layout()

        # Return the figure for display or saving
        return fig

    # ======================================================
    # STEP 8: EXPORT EVALUATION RESULTS
    # ======================================================

    def save_results(self, output_path):
        """Save evaluation metrics to a CSV file."""

        # Ensure evaluation results exist before exporting
        if not self.results:
            raise ValueError("Evaluate a model first.")

        # Convert the output path into a Path object
        output_path = Path(output_path)

        # Automatically create the output directory
        # if it does not already exist
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Convert the evaluation results dictionary
        # into a pandas DataFrame containing one row

        # Export the model name and all six evaluation metrics
        # into a CSV file without an additional index column
        pd.DataFrame([self.results]).to_csv(
            output_path,
            index=False
        )

        # Display the location of the exported results
        print(f"Results saved to: {output_path}")

        # Exported results can be used by teammates
        # for final model comparison and visualisation

    # ======================================================
    # STEP 9: EXECUTE THE SHARED EVALUATION PIPELINE
    # ======================================================

    def run(self, y_true, y_pred, y_prob=None):
        """Execute the shared evaluation pipeline."""

        # Calculate all supported evaluation metrics
        results = self.evaluate(
            y_true, y_pred, y_prob
        )

        # Display the overall evaluation metrics
        self.print_results()

        # Display performance for each target class
        self.print_classification_report(
            y_true, y_pred
        )

        # Display the four confusion matrix outcomes
        self.print_confusion_matrix(
            y_true, y_pred
        )

        print("\nModel evaluation completed successfully.")

        # Return the calculated evaluation results
        # so teammates can use them for model comparison
        return results

        # Graph generation and CSV export are separate methods
        # that teammates can call when required


# ==========================================================
# MAIN PROGRAM: TEST THE EVALUATION PIPELINE
# ==========================================================

# Execute this section only when the file is run directly
# This prevents the sample test from running when teammates
# import the ModelEvaluator class into their model files
if __name__ == "__main__":

    # Sample data for testing the evaluation pipeline
    # These are artificial test values, not actual trained
    # machine learning model results

    # Actual maintenance labels
    # 6 non-maintenance cases and 4 maintenance cases
    y_true = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]

    # Predicted maintenance labels
    # Includes correct and incorrect predictions
    # to test the evaluation metrics
    y_pred = [0, 0, 0, 0, 0, 1, 1, 1, 0, 1]

    # Predicted probabilities of maintenance being required
    # Values range between 0 and 1
    y_prob = [
        0.1, 0.2, 0.1, 0.3, 0.2,
        0.7, 0.8, 0.9, 0.4, 0.8
    ]

    # Create an instance of the ModelEvaluator class
    evaluator = ModelEvaluator("Test Model")

    # Execute the shared evaluation pipeline
    evaluator.run(y_true, y_pred, y_prob)
