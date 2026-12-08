
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent


def run_stage(name, module):
    """Execute a pipeline stage and stop if it fails."""

    print(f"\n{'=' * 60}", flush=True)
    print(f"Running: {name}", flush=True)
    print(f"{'=' * 60}", flush=True)

    start_time = time.perf_counter()

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"

    subprocess.run(
        [sys.executable, "-u", "-m", module],
        cwd=ROOT_DIR,
        env=env,
        check=True
    )

    elapsed = time.perf_counter() - start_time

    print(f"\nCompleted: {name}", flush=True)
    print(f"Execution time: {elapsed:.2f} seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Predictive Maintenance ML Pipeline"
    )

    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Reuse existing trained models"
    )

    parser.add_argument(
        "--skip-importance",
        action="store_true",
        help="Skip permutation feature importance"
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    print("=" * 60)
    print("PREDICTIVE MAINTENANCE PIPELINE")
    print("=" * 60)

    try:
        if not args.skip_training:

            run_stage(
                "Data Preprocessing",
                "src.preprocessing"
            )

            run_stage(
                "Decision Tree Training",
                "src.decision_tree"
            )

            run_stage(
                "Random Forest Training",
                "src.random_forest"
            )

            run_stage(
                "Histogram Gradient Boosting Training",
                "src.hist_gradient_boosting"
            )

            run_stage(
                "Neural Network Training",
                "src.neural_network"
            )

        else:
            print("\nSkipping training. Using saved models.")

        run_stage(
            "Model Outputs and Visualisation",
            "src.generate_model_outputs"
        )

        run_stage(
            "Validation Comparison",
            "src.generate_validation_comparison"
        )

        run_stage(
            "Model Comparison",
            "src.model_comparison"
        )

        if not args.skip_importance:

            run_stage(
                "Permutation Feature Importance",
                "src.feature_importance"
            )

        else:
            print("\nSkipping feature importance.")

    except subprocess.CalledProcessError as error:
        print("\nPIPELINE FAILED")
        print(f"Failed command: {error.cmd}")
        print(f"Exit code: {error.returncode}")
        sys.exit(error.returncode)

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Total execution time: {elapsed / 60:.2f} minutes")
    print("=" * 60)


if __name__ == "__main__":
    main()
