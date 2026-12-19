import os
import sys
import json
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import joblib

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config

"""
ACADEMIC PROTOTYPE MODEL TRAINER
=================================
Notice: This model is an academic prototype created for a semester project defense.
It uses a Decision Tree Classifier to predict student academic performance.
"""

FEATURE_ORDER = [
    'attendance', 'previous_exam', 'assignment',
    'study_hours', 'internal_assessment', 'participation', 'previous_gpa'
]
TARGET_COLUMN = 'performance_category'

def train_and_save_decision_tree():
    print("--- Phase 5: Training Decision Tree Classifier ---")

    # 1. Load cleaned dataset
    cleaned_csv_path = os.path.join(os.path.dirname(Config.DATASET_PATH), 'cleaned_student_data.csv')
    if not os.path.exists(cleaned_csv_path):
        cleaned_csv_path = Config.DATASET_PATH

    print(f"[1] Loading dataset from: {cleaned_csv_path}")
    df = pd.read_csv(cleaned_csv_path)

    # 2. Extract features with explicit feature ordering and target
    X = df[FEATURE_ORDER].copy()
    y = df[TARGET_COLUMN].copy()

    # 3. Stratified Train/Test Split (80% Train, 20% Test, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"[2] Stratified Split: X_train {X_train.shape}, X_test {X_test.shape}")

    # 4. Train Decision Tree Classifier (simple, explainable depth)
    dt_classifier = DecisionTreeClassifier(
        criterion='gini',
        max_depth=5,
        min_samples_split=5,
        random_state=42
    )
    dt_classifier.fit(X_train, y_train)

    train_acc = dt_classifier.score(X_train, y_train)
    test_acc = dt_classifier.score(X_test, y_test)
    print(f"[3] Model Trained successfully (Train Acc: {train_acc*100:.2f}%, Test Acc: {test_acc*100:.2f}%)")

    # 5. Save model artifact using joblib
    os.makedirs(os.path.dirname(Config.MODEL_PATH), exist_ok=True)
    joblib.dump(dt_classifier, Config.MODEL_PATH)
    print(f"[4] Saved trained Decision Tree model to: {Config.MODEL_PATH}")

    # 6. Save feature ordering and metadata
    metadata = {
        'feature_order': FEATURE_ORDER,
        'target_classes': dt_classifier.classes_.tolist(),
        'random_state': 42,
        'model_type': 'DecisionTreeClassifier',
        'max_depth': 5,
        'disclaimer': 'Academic prototype model for semester project evaluation. Not for clinical or high-stakes decision making.'
    }

    metadata_path = os.path.join(os.path.dirname(Config.MODEL_PATH), 'feature_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"[5] Saved feature order metadata to: {metadata_path}")

    return dt_classifier, metadata

if __name__ == "__main__":
    train_and_save_decision_tree()
