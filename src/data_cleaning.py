
# Import required libraries
from pathlib import Path  # Handle file and folder paths

import numpy as np        # Handle numerical values and missing data
import pandas as pd       # Load, manipulate and clean datasets
import yaml              # Read settings from the YAML configuration file

class DataCleaner:
    """Load, validate and clean machine sensor data."""

    # Initialise the DataCleaner class
    def __init__(self, config_path="config/config.yaml"):

        # Locate the root directory of the project
        self.project_root = Path(__file__).resolve().parents[1]

        # Load settings from the YAML configuration file
        with open(
            self.project_root / config_path,
            "r",
            encoding="utf-8"
        ) as file:
            self.config = yaml.safe_load(file)

        # Retrieve the original dataset path from the configuration
        self.data_path = (
            self.project_root / self.config["data"]["path"]
        )

        # Initialise variables used throughout the cleaning pipeline
        self.df = None
        self.original_rows = 0
        self.cleaning_report = {}

    # ==========================================================
    # STEP 1: LOAD THE ORIGINAL DATASET
    # ==========================================================

    def load_data(self):
        """Load the original CSV dataset."""

        # Check whether the dataset exists before loading it
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.data_path}"
            )

        # Read the CSV file into a pandas DataFrame
        self.df = pd.read_csv(self.data_path)

        # Store the original number of rows for comparison later
        self.original_rows = len(self.df)

        # Display basic information about the loaded dataset
        print("\n--- Dataset Loading ---")
        print("Dataset loaded successfully.")
        print(f"Number of rows: {self.df.shape[0]}")
        print(f"Number of columns: {self.df.shape[1]}")

        return self.df

    # ==========================================================
    # STEP 2: VALIDATE THE DATASET
    # ==========================================================

    def validate_data(self):
        """Validate required columns and inspect data quality."""

        # Ensure that the dataset has been loaded
        if self.df is None:
            raise ValueError("Dataset has not been loaded.")

        # Retrieve all required column names from config.yaml
        # This includes sensor columns, excluded columns,
        # the target variable, timestamp and machine ID
        required_columns = (
            self.config["features"]["sensor_columns"]
            + self.config["features"]["exclude_columns"]
            + [
                self.config["data"]["target"],
                self.config["data"]["timestamp"],
                self.config["data"]["machine_id"]
            ]
        )

        # Identify any required columns missing from the dataset
        missing_columns = [
            col for col in required_columns
            if col not in self.df.columns
        ]

        # Stop the pipeline if required columns are missing
        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        print("\n--- Data Validation ---")
        print("All required columns are present.")

        # Count missing values in each column
        print("\nMissing values:")
        print(self.df.isnull().sum())

        # Count identical duplicate rows
        print(f"\nDuplicate rows: {self.df.duplicated().sum()}")

        # Display the current data type of each column
        print("\nData types:")
        print(self.df.dtypes)

    # ==========================================================
    # STEP 3: CONVERT DATA TYPES
    # ==========================================================

    def convert_data_types(self):
        """Convert timestamps, identifiers and sensor data."""

        # Retrieve column names from the configuration file
        timestamp_col = self.config["data"]["timestamp"]
        machine_col = self.config["data"]["machine_id"]
        target_col = self.config["data"]["target"]

        # Convert timestamps into datetime format
        # Invalid timestamps are converted into missing values
        # Datetime format allows extraction of hours and minutes
        self.df[timestamp_col] = pd.to_datetime(
            self.df[timestamp_col],
            errors="coerce"
        )

        # Convert machine IDs into strings because they represent
        # categorical identifiers rather than numerical measurements
        self.df[machine_col] = self.df[machine_col].astype(
            "string"
        )

        # Loop through all five sensor columns
        for col in self.config["features"]["sensor_columns"]:

            # Convert sensor readings into numerical values
            # Invalid non-numerical readings become missing values
            self.df[col] = pd.to_numeric(
                self.df[col],
                errors="coerce"
            )

            # Replace positive and negative infinity with NaN
            # Infinite values are unsuitable for model training
            self.df[col] = self.df[col].replace(
                [np.inf, -np.inf],
                np.nan
            )

        # Convert the target variable into numerical format
        self.df[target_col] = pd.to_numeric(
            self.df[target_col],
            errors="coerce"
        )

        print("\nData types converted successfully.")

    # ==========================================================
    # STEP 4: REMOVE INVALID RECORDS
    # ==========================================================

    def remove_invalid_records(self):
        """Remove records with invalid identifiers or targets."""

        # Retrieve the required identifier and target columns
        timestamp_col = self.config["data"]["timestamp"]
        machine_col = self.config["data"]["machine_id"]
        target_col = self.config["data"]["target"]

        # Record the number of rows before removing invalid records
        before = len(self.df)

        # Remove rows with missing timestamps, machine IDs
        # or maintenance target values
        # These records cannot be reliably identified or labelled
        self.df = self.df.dropna(
            subset=[timestamp_col, machine_col, target_col]
        )

        # Retain only valid binary classification labels
        # 0 = Maintenance not required
        # 1 = Maintenance required
        self.df = self.df[
            self.df[target_col].isin([0, 1])
        ].copy()

        # Convert the target labels into integers
        self.df[target_col] = self.df[target_col].astype(int)

        # Calculate how many invalid records were removed
        removed = before - len(self.df)

        # Store the result in the cleaning report
        self.cleaning_report["invalid_records_removed"] = removed

        print(f"Invalid records removed: {removed}")

    # ==========================================================
    # STEP 5: REMOVE DUPLICATE RECORDS
    # ==========================================================

    def remove_duplicates(self):
        """Remove identical duplicate records."""

        # Record the number of rows before duplicate removal
        before = len(self.df)

        # Check whether duplicate removal is enabled in config.yaml
        if self.config["cleaning"]["remove_duplicates"]:

            # Remove completely identical rows
            self.df = self.df.drop_duplicates().copy()

        # Calculate the number of duplicate rows removed
        removed = before - len(self.df)

        # Store the result in the cleaning report
        self.cleaning_report["duplicates_removed"] = removed

        print(f"Duplicate rows removed: {removed}")

        # A machine ID and timestamp together identify a reading
        key_columns = [
            self.config["data"]["machine_id"],
            self.config["data"]["timestamp"]
        ]

        # Check whether the same machine has multiple records
        # at the same timestamp
        duplicate_keys = self.df.duplicated(
            subset=key_columns,
            keep=False
        ).sum()

        # Store the number of conflicting records
        self.cleaning_report["duplicate_key_rows"] = int(
            duplicate_keys
        )

        # Stop the pipeline if conflicting readings are detected
        # Manual investigation is required instead of automatically
        # deleting potentially valid information
        if duplicate_keys > 0:
            raise ValueError(
                "Conflicting machine-timestamp records detected. "
                "Review these records before continuing."
            )

    # ==========================================================
    # STEP 6: CLEAN NEGATIVE VIBRATION READINGS
    # ==========================================================

    def clean_vibration(self):
        """Identify and handle invalid vibration readings."""

        # Retrieve the timestamp column name
        timestamp_col = self.config["data"]["timestamp"]

        # Create a Boolean mask identifying negative vibration values
        negative_mask = self.df["vibration"] < 0

        # Retrieve suspected error minutes from config.yaml
        # These are minutes 00, 15, 30 and 45
        error_minutes = self.config["cleaning"][
            "vibration_error_minutes"
        ]

        # Identify negative vibration readings occurring
        # at the specified quarter-hour timestamps
        suspected_mask = (
            negative_mask
            & self.df[timestamp_col].dt.minute.isin(
                error_minutes
            )
        )

        # Count suspected vibration sign errors
        suspected_count = int(suspected_mask.sum())

        # EDA identified 6,667 negative readings following
        # the quarter-hour pattern.
        # This suggests a possible systematic sign-inversion error,
        # but does not confirm the actual cause of the error.
        corrected_count = 0

        # Check whether vibration correction is enabled
        # in the YAML configuration file
        correction_enabled = self.config["cleaning"].get(
            "correct_vibration",
            False
        )

        # Check whether the suspected error pattern has been
        # reviewed and accepted for correction based on EDA
        correction_verified = self.config["cleaning"].get(
            "vibration_sign_verified",
            False
        )

        # Apply correction only when both configuration flags are true
        if correction_enabled and correction_verified:

            # Convert suspected negative readings into positive values
            # Absolute value preserves the original vibration magnitude
            # Example: -50 becomes 50
            self.df.loc[suspected_mask, "vibration"] = (
                self.df.loc[suspected_mask, "vibration"].abs()
            )

            # Record the number of corrected readings
            corrected_count = suspected_count

        # Identify any negative vibration readings remaining
        # after the suspected sign errors have been corrected
        remaining_negative = self.df["vibration"] < 0

        # Count the remaining invalid vibration readings
        invalid_count = int(remaining_negative.sum())

        # Convert remaining negative readings into missing values
        # These readings do not have sufficient evidence for
        # sign correction
        # Missing values will be handled during preprocessing
        self.df.loc[remaining_negative, "vibration"] = np.nan

        # Store the vibration cleaning results
        self.cleaning_report[
            "suspected_vibration_errors"
        ] = suspected_count

        self.cleaning_report[
            "vibration_corrected"
        ] = corrected_count

        self.cleaning_report[
            "invalid_vibration_to_missing"
        ] = invalid_count

        # Display the vibration cleaning results
        print(f"Suspected vibration errors: {suspected_count}")
        print(f"Vibration readings corrected: {corrected_count}")
        print(f"Invalid vibration set to missing: {invalid_count}")

    # ==========================================================
    # STEP 7: VALIDATE OTHER SENSOR READINGS
    # ==========================================================

    def clean_sensor_values(self):
        """Handle physically invalid sensor readings."""

        # Define invalid ranges for selected sensor measurements
        invalid_masks = {

            # Humidity should be between 0% and 100%
            "humidity": (
                (self.df["humidity"] < 0)
                | (self.df["humidity"] > 100)
            ),

            # Negative pressure is treated as invalid
            # under the assumptions of this dataset
            "pressure": self.df["pressure"] < 0,

            # Negative energy consumption is treated as invalid
            # under the assumptions of this dataset
            "energy_consumption": (
                self.df["energy_consumption"] < 0
            )
        }

        # Loop through each sensor and its invalid-value mask
        for column, mask in invalid_masks.items():

            # Count the invalid readings
            count = int(mask.sum())

            # Replace invalid readings with missing values
            # This preserves the remaining information in each row
            self.df.loc[mask, column] = np.nan

            # Store the number of invalid readings in the report
            self.cleaning_report[
                f"invalid_{column}_to_missing"
            ] = count

            print(f"Invalid {column} readings: {count}")

    # ==========================================================
    # STEP 8: SORT DATA CHRONOLOGICALLY
    # ==========================================================

    def sort_data(self):
        """Sort records chronologically."""

        # Retrieve the timestamp and machine ID column names
        timestamp_col = self.config["data"]["timestamp"]
        machine_col = self.config["data"]["machine_id"]

        # Sort records by timestamp, followed by machine ID
        # This prepares the dataset for chronological splitting
        # during the preprocessing stage
        self.df = self.df.sort_values(
            by=[timestamp_col, machine_col]
        ).reset_index(drop=True)

        # Resetting the index gives the sorted rows sequential indices
        print("Dataset sorted chronologically.")

    # ==========================================================
    # STEP 9: GENERATE THE DATA CLEANING SUMMARY
    # ==========================================================

    def generate_summary(self):
        """Display the final data cleaning summary."""

        print("\n--- Data Cleaning Summary ---")

        # Compare the original and remaining number of records
        print(f"Original rows: {self.original_rows}")
        print(f"Remaining rows: {len(self.df)}")
        print(f"Rows removed: {self.original_rows - len(self.df)}")

        print("\nCleaning operations:")

        # Display the results of every recorded cleaning operation
        for operation, count in self.cleaning_report.items():
            print(f"{operation}: {count}")

        # Display missing values remaining after cleaning
        # Missing values are intentionally retained at this stage
        # Median imputation will be performed after dataset splitting
        # to prevent data leakage
        print("\nRemaining missing values:")
        print(self.df.isnull().sum())

        # Retrieve the target column name
        target_col = self.config["data"]["target"]

        # Display the distribution of maintenance labels
        # This helps identify class imbalance in the dataset
        print("\nTarget distribution:")
        print(self.df[target_col].value_counts())

        print("\nData cleaning completed successfully.")

    # ==========================================================
    # STEP 10: EXECUTE THE COMPLETE CLEANING PIPELINE
    # ==========================================================

    def run(self):
        """Execute the complete data cleaning pipeline."""

        # Reset the cleaning report before starting
        self.cleaning_report = {}

        # Load and validate the original dataset
        self.load_data()
        self.validate_data()

        print("\n--- Data Cleaning ---")

        # Execute all cleaning methods in the correct sequence
        self.convert_data_types()
        self.remove_invalid_records()
        self.remove_duplicates()
        self.clean_vibration()
        self.clean_sensor_values()
        self.sort_data()
        self.generate_summary()

        # Return the cleaned DataFrame
        # This allows preprocessing.py to use the cleaned dataset
        return self.df

# ==============================================================
# MAIN PROGRAM
# ==============================================================

# Execute the cleaning pipeline only when this file is run directly
# This prevents automatic execution when the class is imported
# into preprocessing.py
if __name__ == "__main__":

    # Create an instance of the DataCleaner class
    cleaner = DataCleaner()

    # Execute the complete cleaning pipeline
    # Store the cleaned dataset in cleaned_df
    cleaned_df = cleaner.run()