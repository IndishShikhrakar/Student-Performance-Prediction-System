import os
import sys
import pandas as pd
import numpy as np

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config
from dataset.generate_dataset import generate_prototype_dataset, save_dataset
import dataset.preprocess as prep

def run_tests():
    print("==================================================")
    print("   RUNNING PHASE 3 PREPROCESSING TEST SUITE       ")
    print("==================================================")

    # Test 1: Verify Prototype Dataset Generation
    print("\n[Test 1] Testing Prototype Dataset Generation & Save...")
    save_dataset()
    assert os.path.exists(Config.DATASET_PATH), "Error: Dataset CSV was not saved!"
    raw_df = prep.load_raw_dataset()
    assert len(raw_df) == 500, f"Error: Expected 500 records, got {len(raw_df)}"
    print("  [OK] Prototype dataset successfully saved & verified (500 records).")

    # Test 2: Inspection Function Output
    print("\n[Test 2] Testing Dataset Inspection Function...")
    summary = prep.inspect_dataset(raw_df)
    assert summary['total_records'] == 500
    assert summary['num_features'] == 7
    assert 'attendance' in summary['features']
    assert 'previous_gpa' in summary['features']
    assert set(summary['class_distribution'].keys()) == {'Good', 'Average', 'Poor'}
    print("  [OK] Dataset inspection correctly calculated metadata & distribution.")

    # Test 3: Handling Missing Values & Duplicates
    print("\n[Test 3] Testing Missing Value Imputation & Duplicate Removal...")
    sample_dirty_data = raw_df.copy()
    
    # Inject missing value and duplicate row
    sample_dirty_data.loc[0, 'attendance'] = np.nan
    sample_dirty_data = pd.concat([sample_dirty_data, sample_dirty_data.iloc[[10]]], ignore_index=True)
    
    dirty_summary = prep.inspect_dataset(sample_dirty_data)
    assert dirty_summary['missing_values']['attendance'] == 1
    assert dirty_summary['duplicate_rows'] == 1

    cleaned_data = prep.validate_and_clean_data(sample_dirty_data)
    assert cleaned_data['attendance'].isna().sum() == 0, "Error: Missing values were not imputed!"
    assert cleaned_data.duplicated().sum() == 0, "Error: Duplicate rows were not removed!"
    print("  [OK] Missing value median imputation & duplicate row removal verified.")

    # Test 4: Enforcing Feature Range Bounds
    print("\n[Test 4] Testing Feature Numerical Range Bound Validation...")
    out_of_bounds_data = raw_df.copy()
    
    # Inject invalid feature values
    out_of_bounds_data.loc[5, 'attendance'] = 150.0  # Invalid attendance > 100
    out_of_bounds_data.loc[12, 'previous_gpa'] = 6.0   # Invalid GPA > 4.0
    out_of_bounds_data.loc[20, 'study_hours'] = 30.0   # Invalid study hours > 24

    validated_df = prep.validate_and_clean_data(out_of_bounds_data)
    assert len(validated_df) == 497, f"Error: Expected 497 records after dropping 3 out-of-bound rows, got {len(validated_df)}"
    assert (validated_df['attendance'] <= 100.0).all()
    assert (validated_df['previous_gpa'] <= 4.0).all()
    assert (validated_df['study_hours'] <= 24.0).all()
    print("  [OK] Out-of-bound rows successfully filtered out.")

    # Test 5: Feature-Target Separation & Stratified Split Reproducibility
    print("\n[Test 5] Testing Stratified Split Reproducibility (random_state=42)...")
    X, y = prep.separate_features_and_target(raw_df)
    X_tr1, X_te1, y_tr1, y_te1 = prep.perform_stratified_split(X, y, test_size=0.20, random_state=42)
    X_tr2, X_te2, y_tr2, y_te2 = prep.perform_stratified_split(X, y, test_size=0.20, random_state=42)

    assert len(X_tr1) == 400 and len(X_te1) == 100
    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    pd.testing.assert_series_equal(y_tr1, y_tr2)
    print("  [OK] Stratified split is 100% reproducible with fixed random_state=42.")

    print("\n==================================================")
    print("   ALL PHASE 3 PREPROCESSING TESTS PASSED!        ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
