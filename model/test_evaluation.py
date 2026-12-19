import os
import sys
import json

# Ensure root project directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config
from model.evaluation import evaluate_model, get_dashboard_evaluation_metrics

def run_tests():
    print("==================================================")
    print("   RUNNING PHASE 6 MODEL EVALUATION TESTS         ")
    print("==================================================")

    # ---------------------------------------------------------
    # TEST 1: Model Evaluation Execution & Metric Verification
    # ---------------------------------------------------------
    print("\n[Test 1] Running Evaluation on Held-Out Test Set...")
    results = evaluate_model(test_size=0.20, random_state=42)

    assert results['test_set_size'] == 100, f"Expected 100 test samples, got {results['test_set_size']}"
    assert results['train_set_size'] == 400, f"Expected 400 train samples, got {results['train_set_size']}"

    overall = results['overall_metrics']
    assert 0.0 <= overall['accuracy'] <= 1.0, f"Invalid accuracy: {overall['accuracy']}"
    assert 0.0 <= overall['macro_precision'] <= 1.0, f"Invalid macro_precision: {overall['macro_precision']}"
    assert 0.0 <= overall['macro_recall'] <= 1.0, f"Invalid macro_recall: {overall['macro_recall']}"
    assert 0.0 <= overall['macro_f1_score'] <= 1.0, f"Invalid macro_f1_score: {overall['macro_f1_score']}"

    print("  [OK] Empirical overall metrics verified:")
    print(f"       Accuracy:        {overall['accuracy_percentage']}%")
    print(f"       Macro Precision: {overall['macro_precision_percentage']}%")
    print(f"       Macro Recall:    {overall['macro_recall_percentage']}%")
    print(f"       Macro F1-Score:  {overall['macro_f1_percentage']}%")

    # ---------------------------------------------------------
    # TEST 2: Per-Class Metrics Verification
    # ---------------------------------------------------------
    print("\n[Test 2] Verifying Per-Class Metrics (Good, Average, Poor)...")
    per_class = results['per_class_metrics']
    expected_classes = ['Good', 'Average', 'Poor']

    total_support = 0
    for cls in expected_classes:
        assert cls in per_class, f"Class {cls} missing from per-class metrics!"
        m = per_class[cls]
        assert 0.0 <= m['precision'] <= 1.0
        assert 0.0 <= m['recall'] <= 1.0
        assert 0.0 <= m['f1_score'] <= 1.0
        assert m['support'] > 0
        total_support += m['support']
        print(f"  [OK] Class [{cls:<7}]: Prec={m['precision']*100:.2f}%, Rec={m['recall']*100:.2f}%, F1={m['f1_score']*100:.2f}%, Support={m['support']}")

    assert total_support == 100, f"Total class support sum {total_support} != 100"
    print("  [OK] Class support sum matches test set size (100).")

    # ---------------------------------------------------------
    # TEST 3: Confusion Matrix Verification
    # ---------------------------------------------------------
    print("\n[Test 3] Verifying Confusion Matrix Structure & Values...")
    cm_dict = results['confusion_matrix']
    matrix = cm_dict['matrix']

    assert len(matrix) == 3 and all(len(row) == 3 for row in matrix), "Confusion matrix must be 3x3!"
    
    # Calculate sum of elements in confusion matrix
    cm_sum = sum(sum(row) for row in matrix)
    assert cm_sum == 100, f"Confusion matrix element sum {cm_sum} != 100!"

    print("  [OK] 3x3 Confusion Matrix Verified:")
    for label, row in zip(expected_classes, matrix):
        print(f"       True {label:<7}: {row}")

    # ---------------------------------------------------------
    # TEST 4: Verification of Reusable Dashboard Accessor
    # ---------------------------------------------------------
    print("\n[Test 4] Verifying Reusable Dashboard Accessor Function...")
    dash_metrics = get_dashboard_evaluation_metrics()
    assert dash_metrics['overall_metrics']['accuracy'] == overall['accuracy']
    print("  [OK] Reusable dashboard metrics accessor verified.")

    print("\n==================================================")
    print("   ALL PHASE 6 MODEL EVALUATION TESTS PASSED!     ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
