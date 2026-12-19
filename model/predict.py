import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config

_model_cache = None
_metadata_cache = None

def get_model_and_metadata():
    """Loads and caches the Decision Tree model and feature metadata."""
    global _model_cache, _metadata_cache

    if _model_cache is None:
        if not os.path.exists(Config.MODEL_PATH):
            # Auto-train model if artifact not yet present
            from model.train import train_and_save_decision_tree
            train_and_save_decision_tree()

        _model_cache = joblib.load(Config.MODEL_PATH)

    if _metadata_cache is None:
        metadata_path = os.path.join(os.path.dirname(Config.MODEL_PATH), 'feature_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                _metadata_cache = json.load(f)
        else:
            _metadata_cache = {
                'feature_order': ['attendance', 'previous_exam', 'assignment', 'study_hours', 'internal_assessment', 'participation', 'previous_gpa'],
                'target_classes': ['Average', 'Good', 'Poor']
            }

    return _model_cache, _metadata_cache

def predict_student_performance(
    attendance, previous_exam, assignment,
    study_hours, internal_assessment, participation, previous_gpa
):
    """
    Reusable prediction function for Student Performance Prediction System.
    Accepts 7 student academic metrics, enforces feature order, and returns predicted class and probabilities.
    
    Returns:
        dict: {
            'predicted_class': str,
            'confidence_score': float,
            'class_probabilities': dict,
            'feature_inputs': dict,
            'disclaimer': str
        }
    """
    model, metadata = get_model_and_metadata()
    feature_order = metadata.get('feature_order', [
        'attendance', 'previous_exam', 'assignment',
        'study_hours', 'internal_assessment', 'participation', 'previous_gpa'
    ])

    # Construct input record matching exact feature order
    feature_values = {
        'attendance': float(attendance),
        'previous_exam': float(previous_exam),
        'assignment': float(assignment),
        'study_hours': float(study_hours),
        'internal_assessment': float(internal_assessment),
        'participation': float(participation),
        'previous_gpa': float(previous_gpa)
    }

    # Order features into a DataFrame according to feature_order metadata
    input_df = pd.DataFrame([[feature_values[col] for col in feature_order]], columns=feature_order)

    # Model inference
    predicted_class = str(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    classes = model.classes_

    # Map class probabilities
    class_probs = {str(cls): round(float(prob), 4) for cls, prob in zip(classes, probabilities)}
    confidence_score = round(float(np.max(probabilities)) * 100.0, 2)

    return {
        'predicted_class': predicted_class,
        'confidence_score': confidence_score,
        'class_probabilities': class_probs,
        'feature_inputs': feature_values,
        'disclaimer': "Academic prototype model for semester project evaluation. Not for clinical or high-stakes decision making."
    }
