
# Import required libraries
from pathlib import Path  # Handle file and folder paths

import numpy as np        # Perform mathematical calculations
import pandas as pd       
import yaml             

# Import scikit-learn preprocessing tools
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Import the DataCleaner class from data_cleaning.py
from src.data_cleaning import DataCleaner


# ==========================================================
# PART 1: FEATURE ENGINEERING
# ==========================================================

class FeatureEngineer:
    """Generate and select features for predictive maintenance."""

    def __init__(self, config):

        # Store configuration settings for feature engineering
        self.config = config

    def transform(self, df):
        """Generate features and remove unwanted columns."""

        # Create a copy to avoid modifying the original DataFrame
        df = df.copy()

        # Retrieve column names from config.yaml
        timestamp_col = self.config["data"]["timestamp"]
        machine_col = self.config["data"]["machine_id"]
        target_col = self.config["data"]["target"]

        # --------------------------------------------------
        # STEP 1: GENERATE CYCLICAL HOURLY FEATURES
        # --------------------------------------------------

        # Convert minutes into a fraction of an hour
        hour = (
            df[timestamp_col].dt.hour
            + df[timestamp_col].dt.minute / 60
        )

        # Apply sine and cosine transformations
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

        # --------------------------------------------------
        # STEP 2: GENERATE CYCLICAL WEEKLY FEATURES
        # --------------------------------------------------

        # Extract the day of the week from the timestamp
        day = df[timestamp_col].dt.day_of_week  # Monday = 0, Sunday = 6

        # Represent the seven days as a continuous weekly cycle
        df["day_sin"] = np.sin(2 * np.pi * day / 7)
        df["day_cos"] = np.cos(2 * np.pi * day / 7)

        # --------------------------------------------------
        # STEP 3: GENERATE MISSING-VALUE INDICATORS
        # --------------------------------------------------

        # Identify whether a temperature reading is missing
        df["temperature_missing"] = (
            df["temperature"].isna().astype(int)          
            # 1 = Missing reading
            # 0 = Available reading
        )

        # Identify whether a vibration reading is missing
        df["vibration_missing"] = (
            df["vibration"].isna().astype(int)
        )

        # --------------------------------------------------
        # STEP 4: SELECT APPROPRIATE INPUT FEATURES
        # --------------------------------------------------

        # temperature, vibration, humidity,
        # pressure and energy_consumption
        
        selected_columns = (
            self.config["features"]["sensor_columns"]
            + [
                machine_col,
                "hour_sin",
                "hour_cos",
                "day_sin",
                "day_cos",
                "temperature_missing",
                "vibration_missing",
                timestamp_col,
                target_col
            ]
        )

        # excluded columns reveal maintenance target
        df = df[selected_columns].copy()

        # Display the feature engineering results
        print("\n--- Feature Engineering ---")
        print("Cyclical time features generated.")
        print("Missing-value indicators generated.")
        print("Potential data leakage columns excluded.")

        # Return the engineered dataset for splitting
        return df


# ==========================================================
# PART 2: SHARED DATASET SPLITTING AND PREPROCESSING
# ==========================================================

class DataPreprocessor:
    """Prepare shared training and testing datasets."""

    def __init__(self, config_path="config/config.yaml"):

        # Locate the root directory of the project
        self.project_root = Path(__file__).resolve().parents[1]

        # Load settings from the YAML configuration file
        with open(
            self.project_root / config_path,
            "r", # read mode
            encoding="utf-8" # text encoding format
        ) as file:
            self.config = yaml.safe_load(file)

        # Store the configuration path for DataCleaner
        self.config_path = config_path

        # Create an instance of the FeatureEngineer class
        self.feature_engineer = FeatureEngineer(self.config)

        # Initialise the preprocessing transformer
        # and final feature names
        self.preprocessor = None
        self.feature_names = None

    # ======================================================
    # STEP 5: SHARED CHRONOLOGICAL DATASET SPLITTING
    # ======================================================

    def split_data(self, df):
        """Split data chronologically without timestamp overlap."""

        # Retrieve timestamp and target column names
        timestamp_col = self.config["data"]["timestamp"]
        target_col = self.config["data"]["target"]

        # Retrieve the testing ratio from config.yaml
        test_size = self.config["split"]["test_size"]

        # Ensure the testing ratio is valid
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")

        # Ensure chronological splitting is selected
        if self.config["split"]["method"] != "chronological":
            raise ValueError("Unsupported splitting method.")

        # Sort all records from earliest to latest
        df = df.sort_values(timestamp_col).reset_index(drop=True)

        # Calculate the approximate 80% splitting position
        split_index = int(len(df) * (1 - test_size))

        # Retrieve the timestamp at the splitting position
        split_timestamp = df.iloc[split_index][timestamp_col]

        # Assign earlier records to the training dataset
        train_df = df[
            df[timestamp_col] < split_timestamp
        ].copy()

        # Assign records at or after the split timestamp to the testing dataset
        test_df = df[
            df[timestamp_col] >= split_timestamp
        ].copy()

        # Ensure neither dataset is empty
        if train_df.empty or test_df.empty:
            raise ValueError("Training or testing dataset is empty.")

        # --------------------------------------------------
        # SEPARATE INPUT FEATURES AND TARGET LABELS
        # --------------------------------------------------

        # X_train contains the training input features
        X_train = train_df.drop(
            columns=[target_col, timestamp_col]
        )

        # X_test contains the testing input features
        X_test = test_df.drop(
            columns=[target_col, timestamp_col]
        )

        # y_train contains the correct training labels
        # y_test contains the correct testing labels
        y_train = train_df[target_col]
        y_test = test_df[target_col]

        # Display the dataset splitting results
        print("\n--- Dataset Splitting ---")
        print(f"Training records: {len(X_train)}")
        print(f"Testing records: {len(X_test)}")
        print(f"Split timestamp: {split_timestamp}")

        # Display the target distribution of the training data
        print("\nTraining target distribution:")
        print(y_train.value_counts())

        # Display the target distribution of the testing data
        print("\nTesting target distribution:")
        print(y_test.value_counts())

        # Return the four datasets required for machine learning
        return X_train, X_test, y_train, y_test

    # ======================================================
    # STEP 6: BUILD THE PREPROCESSING TRANSFORMER
    # ======================================================

    def build_preprocessor(self):
        """Build the shared preprocessing transformer."""

        # --------------------------------------------------
        # GROUP FEATURES ACCORDING TO THEIR DATA TYPES
        # --------------------------------------------------

        numerical_features = (
            self.config["features"]["sensor_columns"]
            + [
                "hour_sin",
                "hour_cos",
                "day_sin",
                "day_cos"
            ]
        )

        # Binary features contain only 0 or 1
        binary_features = [
            "temperature_missing",
            "vibration_missing"
        ]

        # Machine ID is a categorical feature
        categorical_features = [
            self.config["data"]["machine_id"]
        ]

        # --------------------------------------------------
        # NUMERICAL PIPELINE: IMPUTATION AND SCALING
        # --------------------------------------------------

        # applies numerical preprocessing and operations in the specified order
        numerical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",

                    # Replace missing numerical values using
                    # the configured imputation strategy
                    # The current strategy is median imputation
                    SimpleImputer(
                        strategy=self.config["cleaning"][
                            "temperature_imputation"
                        ]
                    )
                ),
                
                # benefit NN because they learn by adjusting weights during training

                # This places numerical features on comparable scale
                ("scaler", StandardScaler())
            ]
        )

        # --------------------------------------------------
        # CATEGORICAL PIPELINE: ONE-HOT ENCODING
        # --------------------------------------------------

        # Convert categorical machine IDs into binary columns
        # Machine_1 = [1, 0, 0]
        # Machine_2 = [0, 1, 0]
        # Machine_3 = [0, 0, 1]

        # avoids artificial ranking
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "encoder",
                    OneHotEncoder(

                        # Ignore previously unseen machine IDs
                        handle_unknown="ignore",

                        # Return a dense array rather than
                        # a sparse matrix
                        sparse_output=False
                    )
                )
            ]
        )

        # --------------------------------------------------
        # COMBINE ALL PREPROCESSING OPERATIONS
        # --------------------------------------------------

        # ColumnTransformer applies different transformations
        # to different groups of columns
        self.preprocessor = ColumnTransformer(
            transformers=[
                (
                    # Apply imputation and scaling
                    # to numerical features
                    "numerical",
                    numerical_pipeline,
                    numerical_features
                ),
                (
                    # Apply one-hot encoding
                    # to categorical features
                    "categorical",
                    categorical_pipeline,
                    categorical_features
                ),
                (
                    # Retain missing-value indicators unchanged
                    "binary",
                    "passthrough",
                    binary_features
                )
            ],

            # Exclude columns not explicitly selected above
            remainder="drop",

            # Keep feature names without transformer prefixes
            verbose_feature_names_out=False
        )

        # Return the shared preprocessing transformer
        return self.preprocessor

    # ======================================================
    # STEP 7: FIT AND TRANSFORM THE DATASETS
    # ======================================================

    def transform_data(self, X_train, X_test):
        """Fit on training data and transform both datasets."""

        # Build the transformer if it has not been created
        if self.preprocessor is None:
            self.build_preprocessor()

        # --------------------------------------------------
        # FIT AND TRANSFORM TRAINING DATA
        # --------------------------------------------------

        # fit_transform() learns preprocessing parameters from the training dataset and applies them

        # - Median values for missing-value imputation
        # - Mean and standard deviation for scaling
        # - Machine ID categories for one-hot encoding
        
        X_train_processed = self.preprocessor.fit_transform(
            X_train
        )

        # --------------------------------------------------
        # TRANSFORM TESTING DATA
        # --------------------------------------------------

        # This ensures that testing data remains unseen during the fitting process
        X_test_processed = self.preprocessor.transform(
            X_test
        )

        # Retrieve the names of all transformed features
        self.feature_names = (
            self.preprocessor.get_feature_names_out()
        )

        # Convert the processed training array into a DataFrame
        # Retain feature names and original row indices
        X_train_processed = pd.DataFrame(
            X_train_processed,
            columns=self.feature_names,
            index=X_train.index
        )

        # Convert the processed testing array into a DataFrame
        # Retain feature names and original row indices
        X_test_processed = pd.DataFrame(
            X_test_processed,
            columns=self.feature_names,
            index=X_test.index
        )

        # --------------------------------------------------
        # DISPLAY FINAL PREPROCESSING RESULTS
        # --------------------------------------------------

        print("\n--- Preprocessing Results ---")

        # Expected results for the current dataset:
        print(f"Training shape: {X_train_processed.shape}")
        print(f"Testing shape: {X_test_processed.shape}")

        # Check whether missing values remain in training data
        print(
            "Training missing values:",
            X_train_processed.isnull().sum().sum()
        )

        # Check whether missing values remain in testing data
        print(
            "Testing missing values:",
            X_test_processed.isnull().sum().sum()
        )

        # Display the total number of final input features
        print(f"Total features: {len(self.feature_names)}")

        # Return both fully preprocessed input datasets
        return X_train_processed, X_test_processed

    # ======================================================
    # STEP 8: PREPARE RAW TRAINING AND TESTING DATA
    # ======================================================

    def prepare_raw_data(self):
        """Clean, engineer and split data before fitting."""

        # Create an instance of DataCleaner using the same configuration file
        cleaner = DataCleaner(self.config_path)

        # Execute the complete data cleaning pipeline from data_cleaning.py
        cleaned_df = cleaner.run()

        # Apply feature engineering to the cleaned dataset
        engineered_df = self.feature_engineer.transform(
            cleaned_df
        )

        # Split the engineered dataset chronologically
        # without fitting preprocessing transformations yet
        return self.split_data(engineered_df)

    # ======================================================
    # STEP 9: EXECUTE THE COMPLETE PREPROCESSING PIPELINE
    # ======================================================

    def run(self):
        """Execute the complete preprocessing pipeline."""

        # Execute data cleaning, feature engineering and chronological dataset splitting
        X_train, X_test, y_train, y_test = (
            self.prepare_raw_data()
        )

        # Build the preprocessing transformer
        self.build_preprocessor()

        # Apply median imputation, standard scaling and one-hot encoding to the datasets
        X_train, X_test = self.transform_data(
            X_train,
            X_test
        )

        print("\nPreprocessing completed successfully.")

        # Return the final datasets for model training
        # and final model evaluation
        return X_train, X_test, y_train, y_test


# ==========================================================
# MAIN PROGRAM
# ==========================================================

# This prevents automatic execution when teammates import the DataPreprocessor class into their model files
if __name__ == "__main__":

    # Create an instance of the DataPreprocessor class
    processor = DataPreprocessor()

    # Execute the complete data preparation pipeline
    X_train, X_test, y_train, y_test = processor.run()

    print("\n--- Final Dataset ---")

    # X_train = Training input features, X_test = Testing input features
    # y_train = Training target labels, y_test = Testing target labels
    print(f"X_train: {X_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")

    # Display all final input feature names
    print("\nFeature names:")
    print(processor.feature_names)
