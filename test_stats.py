import os
import sys
import numpy as np
import pandas as pd

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from stats import (
    calculate_descriptive_stats,
    calculate_class_distribution,
    calculate_correlation_matrix,
    get_full_statistical_analysis
)

def run_tests():
    print("==================================================")
    print("   RUNNING PHASE 4 STATISTICAL ANALYSIS TESTS     ")
    print("==================================================")

    # ---------------------------------------------------------
    # TEST 1: Manually Verifiable Numerical Example
    # ---------------------------------------------------------
    print("\n[Test 1] Verifying Descriptive Stats Against Known Math Values...")
    manual_sample = [
        {'attendance': 80.0, 'previous_exam': 85.0, 'assignment': 90.0, 'study_hours': 6.0, 'internal_assessment': 25.0, 'participation': 80.0, 'previous_gpa': 3.5, 'performance_category': 'Good'},
        {'attendance': 90.0, 'previous_exam': 95.0, 'assignment': 92.0, 'study_hours': 8.0, 'internal_assessment': 28.0, 'participation': 90.0, 'previous_gpa': 3.8, 'performance_category': 'Good'},
        {'attendance': 70.0, 'previous_exam': 65.0, 'assignment': 70.0, 'study_hours': 4.0, 'internal_assessment': 18.0, 'participation': 70.0, 'previous_gpa': 2.8, 'performance_category': 'Average'},
        {'attendance': 60.0, 'previous_exam': 55.0, 'assignment': 60.0, 'study_hours': 3.0, 'internal_assessment': 15.0, 'participation': 60.0, 'previous_gpa': 2.2, 'performance_category': 'Average'},
        {'attendance': 100.0, 'previous_exam': 40.0, 'assignment': 48.0, 'study_hours': 2.0, 'internal_assessment': 10.0, 'participation': 50.0, 'previous_gpa': 1.8, 'performance_category': 'Poor'}
    ]

    stats = calculate_descriptive_stats(manual_sample)
    att_stats = stats['attendance']

    # Hand calculation verification for attendance: [80, 90, 70, 60, 100]
    # Sum = 400, Mean = 80.0, Median = 80.0, Min = 60.0, Max = 100.0
    # Sample Variance (ddof=1) = (400 + 100 + 0 + 100 + 400) / 4 = 250.0
    # Std Dev = sqrt(250.0) = 15.8114
    assert att_stats['count'] == 5, f"Count error: {att_stats['count']}"
    assert att_stats['mean'] == 80.0, f"Mean error: {att_stats['mean']}"
    assert att_stats['median'] == 80.0, f"Median error: {att_stats['median']}"
    assert att_stats['min'] == 60.0, f"Min error: {att_stats['min']}"
    assert att_stats['max'] == 100.0, f"Max error: {att_stats['max']}"
    assert att_stats['variance'] == 250.0, f"Variance error: {att_stats['variance']}"
    assert att_stats['std'] == 15.8114, f"Std error: {att_stats['std']}"

    print("  [OK] Attendance Stats Verified:")
    print(f"       Count={att_stats['count']}, Mean={att_stats['mean']}, Median={att_stats['median']}")
    print(f"       Min={att_stats['min']}, Max={att_stats['max']}, Std={att_stats['std']}, Var={att_stats['variance']}")

    # ---------------------------------------------------------
    # TEST 2: Class Distribution Verification
    # ---------------------------------------------------------
    print("\n[Test 2] Verifying Class Distribution Calculations...")
    dist_report = calculate_class_distribution(manual_sample)
    dist = dist_report['distribution']

    # 2 Good (40%), 2 Average (40%), 1 Poor (20%)
    assert dist_report['total_students'] == 5
    assert dist['Good']['count'] == 2 and dist['Good']['percentage'] == 40.0
    assert dist['Average']['count'] == 2 and dist['Average']['percentage'] == 40.0
    assert dist['Poor']['count'] == 1 and dist['Poor']['percentage'] == 20.0

    print("  [OK] Class Distribution Verified:")
    print(f"       Good:    {dist['Good']['count']} ({dist['Good']['percentage']}%)")
    print(f"       Average: {dist['Average']['count']} ({dist['Average']['percentage']}%)")
    print(f"       Poor:    {dist['Poor']['count']} ({dist['Poor']['percentage']}%)")

    # ---------------------------------------------------------
    # TEST 3: Correlation Matrix Verification
    # ---------------------------------------------------------
    print("\n[Test 3] Verifying Correlation Matrix Properties...")
    corr_matrix = calculate_correlation_matrix(manual_sample)
    
    # Check self-correlation is 1.0
    for feature in ['attendance', 'previous_exam', 'study_hours']:
        assert corr_matrix[feature][feature] == 1.0, f"Self-correlation not 1.0 for {feature}"
    
    # Check symmetry: corr(A, B) == corr(B, A)
    val_ab = corr_matrix['attendance']['previous_exam']
    val_ba = corr_matrix['previous_exam']['attendance']
    assert val_ab == val_ba, f"Symmetry error: {val_ab} != {val_ba}"
    print(f"  [OK] Correlation Matrix Properties Verified. Pearson(Attendance, PrevExam) = {val_ab}")

    # ---------------------------------------------------------
    # TEST 4: Verification Against Full Dataset File
    # ---------------------------------------------------------
    print("\n[Test 4] Computing Full Report on Actual Prototype Dataset...")
    report = get_full_statistical_analysis(source='dataset')
    
    ds_stats = report['descriptive_statistics']
    ds_dist = report['class_distribution']
    
    assert ds_dist['total_students'] == 500, f"Expected 500 students, got {ds_dist['total_students']}"
    print("  [OK] Full Dataset Report Generated Successfully:")
    print(f"       Total Dataset Records: {ds_dist['total_students']}")
    print("       Features Analyzed:    ", list(ds_stats.keys()))
    print("       Class Counts:         ", ds_dist['distribution'])

    print("\n==================================================")
    print("   ALL PHASE 4 STATISTICAL TESTS PASSED!          ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
