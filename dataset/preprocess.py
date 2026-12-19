import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Ensure root project directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config

# Feature definitions and domain bounds
FEATURE_COLUMNS = [
    'attendance', 'previous_exam', 'assignment',
    'study_hours', 'internal_assessment', 'participation', 'previous_gpa'
]

TARGET_COLUMN = 'performance_category'
VALID_TARGET_CLASSES = {'Good', 'Average', 'Poor'}

FEATURE_BOUNDS = {
    'attendance': (0.0, 100.0),
    'previous_exam': (0.0, 100.0),
    'assignment': (0.0, 100.0),
    'study_hours': (0.0, 24.0),
    'internal_assessment': (0.0, 30.0),
    'participation': (0.0, 100.0),
    'previous_gpa': (0.0, 4.0)
}

def load_raw_dataset(csv_path=None):
    """Loads raw dataset CSV into pandas DataFrame."""
    if csv_path is None:
        csv_path = Config.DATASET_PATH
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    return df

def inspect_dataset(df):
    """
    Inspects dataset and returns summary containing:
    - Number of records
    - Number of features
    - Missing values summary
    - Duplicate rows count
    - Class distribution
    - Descriptive statistics
    """
    total_records = len(df)
    features = [col for col in df.columns if col != TARGET_COLUMN]
    num_features = len(features)
    
    missing_values = df.isna().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())

    if TARGET_COLUMN in df.columns:
        class_distribution = df[TARGET_COLUMN].value_counts().to_dict()
    else:
        class_distribution = {}

    descriptive_stats = df[features].describe().round(2).to_dict()

    summary = {
        'total_records': total_records,
        'num_features': num_features,
        'features': features,
        'missing_values': missing_values,
        'duplicate_rows': duplicate_rows,
        'class_distribution': class_distribution,
        'descriptive_statistics': descriptive_stats
    }
    return summary

def validate_and_clean_data(df):
    """
    Cleans and validates the dataset:
    - Removes duplicate rows
    - Handles missing values by median imputation for numerical features
    - Enforces valid range bounds for each feature
    - Filters out invalid target categories
    """
    cleaned_df = df.copy()

    # 1. Remove Duplicate Rows
    cleaned_df = cleaned_df.drop_duplicates()

    # 2. Handle Missing Values
    for col in FEATURE_COLUMNS:
        if col in cleaned_df.columns:
            if cleaned_df[col].isna().sum() > 0:
                median_val = cleaned_df[col].median()
                cleaned_df[col] = cleaned_df[col].fillna(median_val)

    # 3. Enforce Numerical Feature Range Bounds
    for col, (min_val, max_val) in FEATURE_BOUNDS.items():
        if col in cleaned_df.columns:
            # Drop rows with out-of-bound feature values
            in_bound_mask = (cleaned_df[col] >= min_val) & (cleaned_df[col] <= max_val)
            cleaned_df = cleaned_df[in_bound_mask]

    # 4. Filter Invalid Target Classes
    if TARGET_COLUMN in cleaned_df.columns:
        valid_target_mask = cleaned_df[TARGET_COLUMN].isin(VALID_TARGET_CLASSES)
        cleaned_df = cleaned_df[valid_target_mask]

    return cleaned_df

def separate_features_and_target(df):
    """Separates DataFrame into feature matrix X and target array y."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y

def perform_stratified_split(X, y, test_size=0.20, random_state=42):
    """
    Performs stratified train/test split with a fixed random state for reproducibility.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test

def run_preprocessing_pipeline(csv_path=None):
    """
    Runs full Phase 3 Preprocessing Pipeline and displays summary statistics.
    """
    print("==================================================")
    print("      STUDENT DATASET PREPROCESSING PIPELINE      ")
    print("==================================================")

    # 1. Load Raw Dataset
    raw_df = load_raw_dataset(csv_path)
    print(f"\n[1] Loaded Dataset from: {csv_path or Config.DATASET_PATH}")
    
    # 2. Inspect Raw Data
    raw_summary = inspect_dataset(raw_df)
    print("\n--- RAW DATASET INSPECTION SUMMARY ---")
    print(f"Total Records:      {raw_summary['total_records']}")
    print(f"Number of Features: {raw_summary['num_features']} -> {raw_summary['features']}")
    print(f"Duplicate Rows:     {raw_summary['duplicate_rows']}")
    print(f"Missing Values:     {raw_summary['missing_values']}")
    print(f"Class Distribution: {raw_summary['class_distribution']}")

    # 3. Clean & Validate
    cleaned_df = validate_and_clean_data(raw_df)
    print(f"\n[2] Cleaned Dataset: {len(cleaned_df)} records remaining after validation.")

    # Save cleaned dataset
    cleaned_csv_path = os.path.join(os.path.dirname(Config.DATASET_PATH), 'cleaned_student_data.csv')
    cleaned_df.to_csv(cleaned_csv_path, index=False)
    print(f"[OK] Saved cleaned dataset to: {cleaned_csv_path}")

    # 4. Separate Features & Target
    X, y = separate_features_and_target(cleaned_df)
    print(f"\n[3] Features Matrix X shape: {X.shape}, Target y shape: {y.shape}")

    # 5. Stratified Train/Test Split
    X_train, X_test, y_train, y_test = perform_stratified_split(X, y, test_size=0.20, random_state=42)
    print("\n[4] Stratified Train/Test Split (80% Train, 20% Test, random_state=42):")
    print(f"    Train Features (X_train): {X_train.shape}")
    print(f"    Test Features  (X_test):  {X_test.shape}")
    print(f"    Train Target Class Dist:   {y_train.value_counts().to_dict()}")
    print(f"    Test Target Class Dist:    {y_test.value_counts().to_dict()}")

    print("\n==================================================")
    print("   PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY! ")
    print("==================================================")

    return X_train, X_test, y_train, y_test, raw_summary

if __name__ == "__main__":
    run_preprocessing_pipeline()
