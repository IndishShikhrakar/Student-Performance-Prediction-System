import os
import sys
import json
import joblib

# Ensure root project directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config
from model.train import train_and_save_decision_tree
from model.predict import predict_student_performance, get_model_and_metadata

def run_tests():
    print("==================================================")
    print("   RUNNING PHASE 5 MACHINE LEARNING MODEL TESTS   ")
    print("==================================================")

    # ---------------------------------------------------------
    # TEST 1: Model Training & Artifact Generation
    # ---------------------------------------------------------
    print("\n[Test 1] Training Decision Tree & Verifying Saved Artifacts...")
    dt_classifier, metadata = train_and_save_decision_tree()

    assert os.path.exists(Config.MODEL_PATH), "Error: Model joblib file not found!"
    
    metadata_path = os.path.join(os.path.dirname(Config.MODEL_PATH), 'feature_metadata.json')
    assert os.path.exists(metadata_path), "Error: Feature metadata JSON not found!"
    
    print("  [OK] Saved joblib model & metadata verified.")

    # ---------------------------------------------------------
    # TEST 2: Feature Order Verification
    # ---------------------------------------------------------
    print("\n[Test 2] Verifying Saved Feature Ordering...")
    expected_feature_order = [
        'attendance', 'previous_exam', 'assignment',
        'study_hours', 'internal_assessment', 'participation', 'previous_gpa'
    ]
    assert metadata['feature_order'] == expected_feature_order, f"Feature order mismatch: {metadata['feature_order']}"
    print(f"  [OK] Exact 7-feature order verified: {metadata['feature_order']}")

    # ---------------------------------------------------------
    # TEST 3: Model Prediction on Sample Student Profiles
    # ---------------------------------------------------------
    print("\n[Test 3] Testing Inference Function on Sample Students...")

    # Case A: High Performer Student
    sample_good = {
        'attendance': 95.0,
        'previous_exam': 92.0,
        'assignment': 94.0,
        'study_hours': 9.0,
        'internal_assessment': 28.5,
        'participation': 95.0,
        'previous_gpa': 3.9
    }
    res_good = predict_student_performance(**sample_good)
    assert res_good['predicted_class'] in ['Good', 'Average', 'Poor']
    assert 'class_probabilities' in res_good
    assert isinstance(res_good['confidence_score'], float)
    print(f"  [OK] Sample High Performer -> Predicted: {res_good['predicted_class']} (Confidence: {res_good['confidence_score']}%)")
    print(f"       Probabilities: {res_good['class_probabilities']}")

    # Case B: Average Performer Student
    sample_avg = {
        'attendance': 75.0,
        'previous_exam': 65.0,
        'assignment': 70.0,
        'study_hours': 5.0,
        'internal_assessment': 20.0,
        'participation': 70.0,
        'previous_gpa': 2.9
    }
    res_avg = predict_student_performance(**sample_avg)
    assert res_avg['predicted_class'] in ['Good', 'Average', 'Poor']
    print(f"  [OK] Sample Average Performer -> Predicted: {res_avg['predicted_class']} (Confidence: {res_avg['confidence_score']}%)")

    # Case C: Struggling / At-Risk Student
    sample_poor = {
        'attendance': 45.0,
        'previous_exam': 35.0,
        'assignment': 40.0,
        'study_hours': 2.0,
        'internal_assessment': 10.0,
        'participation': 40.0,
        'previous_gpa': 1.8
    }
    res_poor = predict_student_performance(**sample_poor)
    assert res_poor['predicted_class'] in ['Good', 'Average', 'Poor']
    print(f"  [OK] Sample Struggling Student -> Predicted: {res_poor['predicted_class']} (Confidence: {res_poor['confidence_score']}%)")

    # ---------------------------------------------------------
    # TEST 4: Verification of Academic Disclaimer
    # ---------------------------------------------------------
    print("\n[Test 4] Verifying Prototype Academic Disclaimer...")
    assert "Academic prototype model" in res_good['disclaimer']
    print(f"  [OK] Disclaimer Verified: \"{res_good['disclaimer']}\"")

    print("\n==================================================")
    print("   ALL PHASE 5 MACHINE LEARNING TESTS PASSED!     ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
