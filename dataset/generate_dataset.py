import os
import sys
import numpy as np
import pandas as pd

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config

"""
PROTOTYPE DATASET GENERATOR
===========================
Notice: The initial dataset generated below is a synthetic prototype dataset specifically 
created for the semester project 'AI-Based Student Performance Prediction System'.
It is designed to model realistic academic relationships between study hours, attendance,
exam marks, GPA, and student performance categories ('Good', 'Average', 'Poor').
"""

def generate_prototype_dataset(num_samples=500, random_seed=42):
    np.random.seed(random_seed)

    # 1. Generate core features within realistic domains
    attendance = np.random.uniform(45.0, 100.0, num_samples)
    previous_exam = np.random.uniform(30.0, 100.0, num_samples)
    assignment = np.random.uniform(40.0, 100.0, num_samples)
    study_hours = np.random.uniform(1.0, 12.0, num_samples)
    internal_assessment = np.random.uniform(8.0, 30.0, num_samples)
    participation = np.random.uniform(30.0, 100.0, num_samples)
    previous_gpa = np.random.uniform(1.5, 4.0, num_samples)

    # 2. Composite score calculation for domain-informed target assignment
    score = (
        (attendance * 0.20) +
        (previous_exam * 0.25) +
        (assignment * 0.15) +
        (study_hours * 8.33 * 0.10) +
        ((internal_assessment / 30.0 * 100.0) * 0.15) +
        (participation * 0.05) +
        ((previous_gpa / 4.0 * 100.0) * 0.10)
    )

    # Add realistic variation
    noise = np.random.normal(0, 3.5, num_samples)
    final_score = score + noise

    # Categorize into Good (> 72), Average (52 - 72), Poor (< 52)
    categories = []
    for sc in final_score:
        if sc >= 72:
            categories.append('Good')
        elif sc >= 52:
            categories.append('Average')
        else:
            categories.append('Poor')

    df = pd.DataFrame({
        'attendance': np.round(attendance, 1),
        'previous_exam': np.round(previous_exam, 1),
        'assignment': np.round(assignment, 1),
        'study_hours': np.round(study_hours, 1),
        'internal_assessment': np.round(internal_assessment, 1),
        'participation': np.round(participation, 1),
        'previous_gpa': np.round(previous_gpa, 2),
        'performance_category': categories
    })

    return df

def save_dataset():
    os.makedirs(os.path.dirname(Config.DATASET_PATH), exist_ok=True)
    df = generate_prototype_dataset()
    df.to_csv(Config.DATASET_PATH, index=False)
    print(f"[OK] Prototype dataset created with {len(df)} records at: {Config.DATASET_PATH}")
    print("     Note: Documented as synthetic prototype dataset for semester project initial training.")

if __name__ == "__main__":
    save_dataset()
