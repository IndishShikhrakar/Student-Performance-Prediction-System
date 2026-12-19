import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import joblib

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config

def generate_synthetic_dataset(num_samples=500, random_seed=42):
    """Generates realistic student academic performance dataset"""
    np.random.seed(random_seed)
    
    # Feature distributions
    attendance = np.random.uniform(40, 100, num_samples)
    prev_exam = np.random.uniform(30, 100, num_samples)
    assignment = np.random.uniform(35, 100, num_samples)
    study_hrs = np.random.uniform(1, 12, num_samples)
    internal_ass = np.random.uniform(8, 30, num_samples)
    participation = np.random.uniform(30, 100, num_samples)
    gpa = np.random.uniform(1.5, 4.0, num_samples)

    # Compute weighted performance score
    composite_score = (
        (attendance * 0.20) +
        (prev_exam * 0.25) +
        (assignment * 0.15) +
        (study_hrs * 10 * 0.10) +
        ((internal_ass / 30 * 100) * 0.15) +
        (participation * 0.05) +
        ((gpa / 4.0 * 100) * 0.10)
    )

    # Add realistic random variation/noise
    noise = np.random.normal(0, 3, num_samples)
    final_score = composite_score + noise

    # Target class logic: Good (>72), Average (52-72), Poor (<52)
    categories = []
    for score in final_score:
        if score >= 72:
            categories.append('Good')
        elif score >= 52:
            categories.append('Average')
        else:
            categories.append('Poor')

    df = pd.DataFrame({
        'attendance_percentage': np.round(attendance, 1),
        'previous_exam_marks': np.round(prev_exam, 1),
        'assignment_marks': np.round(assignment, 1),
        'study_hours': np.round(study_hrs, 1),
        'internal_assessment_marks': np.round(internal_ass, 1),
        'class_participation': np.round(participation, 1),
        'previous_gpa': np.round(gpa, 2),
        'performance_category': categories
    })

    return df

def train_and_evaluate_model():
    print("--- Phase 2: Decision Tree Model Training & Real Evaluation ---")
    
    # 1. Ensure dataset & model directories exist
    os.makedirs(os.path.dirname(Config.DATASET_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(Config.MODEL_PATH), exist_ok=True)

    # 2. Generate and save dataset
    df = generate_synthetic_dataset(num_samples=500, random_seed=42)
    df.to_csv(Config.DATASET_PATH, index=False)
    print(f"[OK] Dataset saved to: {Config.DATASET_PATH} (500 records)")

    # 3. Features & Target
    feature_cols = [
        'attendance_percentage', 'previous_exam_marks', 'assignment_marks',
        'study_hours', 'internal_assessment_marks', 'class_participation', 'previous_gpa'
    ]
    X = df[feature_cols]
    y = df['performance_category']

    # 4. Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 5. Train Decision Tree Classifier
    dt_classifier = DecisionTreeClassifier(
        criterion='gini',
        max_depth=5,
        min_samples_split=5,
        random_state=42
    )
    dt_classifier.fit(X_train, y_train)
    print("[OK] DecisionTreeClassifier trained successfully!")

    # 6. Evaluate on Test Dataset (Actual predictions)
    y_pred = dt_classifier.predict(X_test)
    y_pred_proba = dt_classifier.predict_proba(X_test)

    # Calculate actual metrics
    labels = ['Good', 'Average', 'Poor']
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average='macro', labels=labels)
    rec_macro = recall_score(y_test, y_pred, average='macro', labels=labels)
    f1_macro = f1_score(y_test, y_pred, average='macro', labels=labels)

    conf_matrix = confusion_matrix(y_test, y_pred, labels=labels).tolist()
    report = classification_report(y_test, y_pred, labels=labels, output_dict=True)

    metrics = {
        'test_size': len(y_test),
        'train_size': len(y_train),
        'accuracy': round(float(acc), 4),
        'precision_macro': round(float(prec_macro), 4),
        'recall_macro': round(float(rec_macro), 4),
        'f1_macro': round(float(f1_macro), 4),
        'confusion_matrix': {
            'labels': labels,
            'matrix': conf_matrix
        },
        'per_class_metrics': {
            label: {
                'precision': round(float(report[label]['precision']), 4),
                'recall': round(float(report[label]['recall']), 4),
                'f1_score': round(float(report[label]['f1-score']), 4),
                'support': int(report[label]['support'])
            } for label in labels
        }
    }

    # 7. Save Model & Metrics
    joblib.dump(dt_classifier, Config.MODEL_PATH)
    print(f"[OK] Model artifact saved to: {Config.MODEL_PATH}")

    with open(Config.METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"[OK] Empirical evaluation metrics saved to: {Config.METRICS_PATH}")

    # Output summary
    print("\nModel Performance Summary (Calculated from Test Data):")
    print(f"Accuracy:        {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro Precision: {metrics['precision_macro'] * 100:.2f}%")
    print(f"Macro Recall:    {metrics['recall_macro'] * 100:.2f}%")
    print(f"Macro F1-Score:  {metrics['f1_macro'] * 100:.2f}%")
    print("\nConfusion Matrix [Good, Average, Poor]:")
    for row in conf_matrix:
        print(" ", row)

if __name__ == "__main__":
    train_and_evaluate_model()
