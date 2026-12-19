import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Ensure root project directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config
from dataset.preprocess import (
    load_raw_dataset, validate_and_clean_data,
    separate_features_and_target, perform_stratified_split
)

LABELS = ['Good', 'Average', 'Poor']

def evaluate_model(test_size=0.20, random_state=42):
    """
    Evaluates the trained Decision Tree Classifier against held-out test data.
    Calculates genuine, non-fabricated Accuracy, Precision, Recall, F1-score (per-class & macro),
    and Confusion Matrix.
    
    Returns:
        dict: Structured evaluation results for model evaluation dashboard.
    """
    # 1. Load trained model
    if not os.path.exists(Config.MODEL_PATH):
        raise FileNotFoundError(f"Model artifact not found at: {Config.MODEL_PATH}. Train model first.")

    model = joblib.load(Config.MODEL_PATH)

    # 2. Load dataset and reproduce exact stratified split (random_state=42)
    raw_df = load_raw_dataset()
    cleaned_df = validate_and_clean_data(raw_df)
    X, y = separate_features_and_target(cleaned_df)
    
    X_train, X_test, y_train, y_test = perform_stratified_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 3. Generate actual predictions on held-out test dataset
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # 4. Calculate empirical metrics
    acc = float(accuracy_score(y_test, y_pred))
    macro_prec = float(precision_score(y_test, y_pred, average='macro', labels=LABELS))
    macro_rec = float(recall_score(y_test, y_pred, average='macro', labels=LABELS))
    macro_f1 = float(f1_score(y_test, y_pred, average='macro', labels=LABELS))

    # Confusion matrix (True labels vs Predicted labels)
    conf_mat = confusion_matrix(y_test, y_pred, labels=LABELS).tolist()

    # Classification report dict
    report = classification_report(y_test, y_pred, labels=LABELS, output_dict=True)

    # Per-class metrics
    per_class_metrics = {}
    for label in LABELS:
        per_class_metrics[label] = {
            'precision': round(float(report[label]['precision']), 4),
            'recall': round(float(report[label]['recall']), 4),
            'f1_score': round(float(report[label]['f1-score']), 4),
            'support': int(report[label]['support'])
        }

    # Total test counts per class
    test_support_counts = {label: int(report[label]['support']) for label in LABELS}

    evaluation_results = {
        'test_set_size': len(y_test),
        'train_set_size': len(y_train),
        'random_state': random_state,
        'overall_metrics': {
            'accuracy': round(acc, 4),
            'accuracy_percentage': round(acc * 100.0, 2),
            'macro_precision': round(macro_prec, 4),
            'macro_precision_percentage': round(macro_prec * 100.0, 2),
            'macro_recall': round(macro_rec, 4),
            'macro_recall_percentage': round(macro_rec * 100.0, 2),
            'macro_f1_score': round(macro_f1, 4),
            'macro_f1_percentage': round(macro_f1 * 100.0, 2)
        },
        'per_class_metrics': per_class_metrics,
        'confusion_matrix': {
            'labels': LABELS,
            'matrix': conf_mat,
            'rows_description': 'True Labels (Good, Average, Poor)',
            'columns_description': 'Predicted Labels (Good, Average, Poor)'
        },
        'test_class_support': test_support_counts
    }

    # 5. Save structured evaluation results to JSON file
    eval_json_path = os.path.join(os.path.dirname(Config.MODEL_PATH), 'evaluation_results.json')
    with open(eval_json_path, 'w') as f:
        json.dump(evaluation_results, f, indent=4)

    return evaluation_results

def get_dashboard_evaluation_metrics():
    """Reusable function for Flask web app dashboard."""
    eval_json_path = os.path.join(os.path.dirname(Config.MODEL_PATH), 'evaluation_results.json')
    if os.path.exists(eval_json_path):
        with open(eval_json_path, 'r') as f:
            return json.load(f)
    return evaluate_model()

if __name__ == "__main__":
    results = evaluate_model()
    print("==================================================")
    print("   MODEL EVALUATION RESULTS (HELD-OUT TEST SET)   ")
    print("==================================================")
    print(f"Test Set Size:    {results['test_set_size']} samples")
    print(f"Accuracy:         {results['overall_metrics']['accuracy_percentage']}%")
    print(f"Macro Precision:  {results['overall_metrics']['macro_precision_percentage']}%")
    print(f"Macro Recall:     {results['overall_metrics']['macro_recall_percentage']}%")
    print(f"Macro F1-Score:   {results['overall_metrics']['macro_f1_percentage']}%")
    print("\n--- PER-CLASS METRICS ---")
    for cls, metrics in results['per_class_metrics'].items():
        print(f"  Class [{cls}]: Precision={metrics['precision']*100:.2f}%, Recall={metrics['recall']*100:.2f}%, F1={metrics['f1_score']*100:.2f}%, Support={metrics['support']}")
    print("\n--- CONFUSION MATRIX (True vs Predicted) ---")
    print(" Labels: ['Good', 'Average', 'Poor']")
    for row_name, row in zip(LABELS, results['confusion_matrix']['matrix']):
        print(f" True {row_name:<7}: {row}")
