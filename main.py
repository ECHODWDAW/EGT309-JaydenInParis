
# Import required Python standard libraries
import argparse      # Handles command-line arguments
import os            # Manages environment variables
import subprocess    # Executes individual pipeline modules
import sys           # Provides access to the Python interpreter and exit codes
import time          # Measures pipeline execution time
from pathlib import Path  # Handles file and directory paths


# Determine the absolute path of the project root directory
# Ensures that pipeline modules execute from the correct directory
# regardless of where the script is launched
ROOT_DIR = Path(__file__).resolve().parent


def run_stage(name, module):
    """
    Execute an individual stage of the machine learning pipeline.

    Parameters:
        name (str): Display name of the pipeline stage.
        module (str): Python module to be executed.

    The function measures execution time and raises an error
    if the module fails to execute successfully.
    """

    # Display the current pipeline stage
    print(f"\n{'=' * 60}", flush=True)
    print(f"Running: {name}", flush=True)
    print(f"{'=' * 60}", flush=True)

    # Record the starting time of the current stage
    start_time = time.perf_counter()

    # Copy the existing environment variables to preserve
    # the current system and Python environment settings
    env = os.environ.copy()

    # Use a non-interactive Matplotlib backend
    # Allows graphs to be generated inside Docker without
    # requiring a graphical user interface
    env["MPLBACKEND"] = "Agg"

    # Disable Python output buffering so that execution
    # progress is displayed immediately in the terminal
    env["PYTHONUNBUFFERED"] = "1"

    # Execute the specified Python module as a separate process
    subprocess.run(
        # Use the same Python interpreter as the main script
        # -u enables unbuffered output
        # -m executes the specified Python module
        [sys.executable, "-u", "-m", module],

        # Set the working directory to the project root
        # Ensures relative dataset and configuration paths work correctly
        cwd=ROOT_DIR,

        # Pass the configured environment variables
        env=env,

        # Raise CalledProcessError if the module fails
        # Prevents subsequent stages from running with incomplete results
        check=True
    )

    # Calculate the total execution time of the current stage
    elapsed = time.perf_counter() - start_time

    # Display the completion status and execution time
    print(f"\nCompleted: {name}", flush=True)
    print(f"Execution time: {elapsed:.2f} seconds", flush=True)


def main():
    """
    Coordinate the complete predictive maintenance ML pipeline.

    The pipeline integrates data preprocessing, model training,
    evaluation, visualisation, model comparison and permutation
    feature importance into a single automated workflow.
    """

    # Initialise the command-line argument parser
    parser = argparse.ArgumentParser(
        description="Predictive Maintenance ML Pipeline"
    )

    # Optional argument to skip preprocessing and the main
    # model training stages when trained models already exist
    # This reduces execution time during evaluation and testing
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Reuse existing trained models"
    )

    # Optional argument to skip permutation feature importance
    # This is useful when only model evaluation is required
    parser.add_argument(
        "--skip-importance",
        action="store_true",
        help="Skip permutation feature importance"
    )

    # Retrieve the command-line arguments supplied by the user
    args = parser.parse_args()

    # Record the starting time of the complete pipeline
    start_time = time.perf_counter()

    # Display the pipeline heading
    print("=" * 60)
    print("PREDICTIVE MAINTENANCE PIPELINE")
    print("=" * 60)

    # Handle execution errors across all pipeline stages
    try:

        # ==================================================
        # Stage 1: Data Preprocessing and Model Training
        # ==================================================

        # Execute preprocessing and training only when
        # the --skip-training argument is not provided
        if not args.skip_training:

            # Clean and preprocess the original dataset
            # Includes feature engineering, chronological splitting,
            # missing-value imputation, scaling and encoding
            run_stage(
                "Data Preprocessing",
                "src.preprocessing"
            )

            # Train and tune the Decision Tree classifier
            run_stage(
                "Decision Tree Training",
                "src.decision_tree"
            )

            # Train and tune the Random Forest classifier
            run_stage(
                "Random Forest Training",
                "src.random_forest"
            )

            # Train and tune the Histogram Gradient Boosting classifier
            run_stage(
                "Histogram Gradient Boosting Training",
                "src.hist_gradient_boosting"
            )

            # Train and tune the Multi-Layer Perceptron
            # Neural Network classifier
            run_stage(
                "Neural Network Training",
                "src.neural_network"
            )

        else:

            # Reuse previously saved trained models instead of
            # repeating preprocessing and the main training stages
            print("\nSkipping training. Using saved models.")

        # ==================================================
        # Stage 2: Model Evaluation and Visualisation
        # ==================================================

        # Generate model evaluation metrics and visualisations
        # for the Neural Network and Histogram Gradient Boosting models
        # Decision Tree and Random Forest generate their individual
        # evaluation outputs through their respective training modules
        run_stage(
            "Model Outputs and Visualisation",
            "src.generate_model_outputs"
        )

        # ==================================================
        # Stage 3: Validation Comparison
        # ==================================================

        # Compare baseline and tuned model performance using
        # cross-validation to assess hyperparameter tuning
        #
        # This stage may perform additional model fitting even
        # when --skip-training is enabled
        run_stage(
            "Validation Comparison",
            "src.generate_validation_comparison"
        )

        # ==================================================
        # Stage 4: Model Comparison
        # ==================================================

        # Compare all four trained machine learning models
        # using their evaluation metrics and predictions
        #
        # Generate comparative visualisations, performance
        # summaries and model size comparisons
        run_stage(
            "Model Comparison",
            "src.model_comparison"
        )

        # ==================================================
        # Stage 5: Permutation Feature Importance
        # ==================================================

        # Execute feature importance analysis only when
        # the --skip-importance argument is not provided
        if not args.skip_importance:

            # Measure the contribution of individual input features
            # by observing the reduction in Average Precision
            # when each feature is randomly shuffled
            #
            # Compare feature importance across all four models
            # using the existing trained models and testing dataset
            run_stage(
                "Permutation Feature Importance",
                "src.feature_importance"
            )

        else:

            # Skip feature importance to reduce execution time
            print("\nSkipping feature importance.")

    # ======================================================
    # Pipeline Error Handling
    # ======================================================

    # Catch errors raised when a pipeline module fails
    except subprocess.CalledProcessError as error:

        # Display the failed command and its exit code
        # to assist with troubleshooting
        print("\nPIPELINE FAILED")
        print(f"Failed command: {error.cmd}")
        print(f"Exit code: {error.returncode}")

        # Terminate the pipeline using the failed process's exit code
        # Prevents the pipeline from reporting false success
        sys.exit(error.returncode)

    # ======================================================
    # Pipeline Completion
    # ======================================================

    # Calculate the total execution time of the complete pipeline
    elapsed = time.perf_counter() - start_time

    # Display the successful completion message
    # Convert the total execution time from seconds to minutes
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Total execution time: {elapsed / 60:.2f} minutes")
    print("=" * 60)


# Main entry point of the automated machine learning pipeline
# Ensures that main() executes only when this script is run directly
# and not when it is imported by another Python module
if __name__ == "__main__":
    main()
