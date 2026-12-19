import os
import sys
import numpy as np
import pandas as pd

# Ensure root project directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from config import Config
import models

NUMERICAL_FEATURES = [
    'attendance', 'previous_exam', 'assignment',
    'study_hours', 'internal_assessment', 'participation', 'previous_gpa'
]

COLUMN_ALIASES = {
    'attendance_percentage': 'attendance',
    'previous_exam_marks': 'previous_exam',
    'assignment_marks': 'assignment',
    'internal_assessment_marks': 'internal_assessment',
    'class_participation': 'participation',
    'prediction': 'performance_category',
    'predicted_category': 'performance_category'
}

def _standardize_dataframe(df):
    """Standardizes column names across CSV dataset and database records."""
    return df.rename(columns=COLUMN_ALIASES)

def calculate_descriptive_stats(data):
    """
    Calculates Count, Mean, Median, Standard Deviation, Minimum, Maximum, and Variance
    for relevant numerical features using pandas and NumPy.
    
    Args:
        data: pandas DataFrame or list of dictionaries
    Returns:
        dict: Feature name -> dict of calculated statistics
    """
    if isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise ValueError("Data must be a pandas DataFrame or a list of dictionaries.")

    df = _standardize_dataframe(df)
    results = {}

    for col in NUMERICAL_FEATURES:
        if col in df.columns and not df[col].dropna().empty:
            series = pd.to_numeric(df[col], errors='coerce').dropna()
            count = int(series.count())
            if count > 0:
                mean = float(np.mean(series))
                median = float(np.median(series))
                std = float(np.std(series, ddof=1)) if count > 1 else 0.0
                variance = float(np.var(series, ddof=1)) if count > 1 else 0.0
                min_val = float(np.min(series))
                max_val = float(np.max(series))

                results[col] = {
                    'count': count,
                    'mean': round(mean, 4),
                    'median': round(median, 4),
                    'std': round(std, 4),
                    'variance': round(variance, 4),
                    'min': round(min_val, 4),
                    'max': round(max_val, 4)
                }
            else:
                results[col] = {'count': 0, 'mean': 0.0, 'median': 0.0, 'std': 0.0, 'variance': 0.0, 'min': 0.0, 'max': 0.0}
        else:
            results[col] = {'count': 0, 'mean': 0.0, 'median': 0.0, 'std': 0.0, 'variance': 0.0, 'min': 0.0, 'max': 0.0}

    return results

def calculate_class_distribution(data, class_column='performance_category'):
    """
    Calculates Count and Percentage for Good, Average, and Poor student performance categories.
    """
    if isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise ValueError("Data must be a pandas DataFrame or a list of dictionaries.")

    df = _standardize_dataframe(df)

    if class_column not in df.columns:
        for alt_col in ['performance_category', 'prediction', 'predicted_category']:
            if alt_col in df.columns:
                class_column = alt_col
                break

    categories = ['Good', 'Average', 'Poor']
    
    if class_column not in df.columns or df[class_column].dropna().empty:
        return {
            'total_students': 0,
            'distribution': {cat: {'count': 0, 'percentage': 0.0} for cat in categories}
        }

    series = df[class_column].dropna().astype(str)
    total_count = len(series)
    counts = series.value_counts().to_dict()

    distribution = {}
    for cat in categories:
        cnt = int(counts.get(cat, 0))
        pct = (cnt / total_count * 100.0) if total_count > 0 else 0.0
        distribution[cat] = {
            'count': cnt,
            'percentage': round(pct, 2)
        }

    return {
        'total_students': total_count,
        'distribution': distribution
    }

def calculate_correlation_matrix(data):
    """
    Calculates Pearson correlation matrix for numerical academic variables.
    """
    if isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise ValueError("Data must be a pandas DataFrame or a list of dictionaries.")

    df = _standardize_dataframe(df)
    available_cols = [col for col in NUMERICAL_FEATURES if col in df.columns]
    
    num_df = df[available_cols].apply(pd.to_numeric, errors='coerce').dropna()

    if num_df.empty or len(num_df) < 2:
        return {}

    corr_df = num_df.corr(method='pearson').round(4)
    return corr_df.to_dict()

def get_full_statistical_analysis(source='dataset'):
    """
    Reusable entry point to load data from dataset CSV or SQLite DB and compute statistics.
    """
    if source == 'dataset' and os.path.exists(Config.DATASET_PATH):
        df = pd.read_csv(Config.DATASET_PATH)
    else:
        records = models.get_all_students()
        df = pd.DataFrame([dict(r) for r in records])

    return {
        'descriptive_statistics': calculate_descriptive_stats(df),
        'class_distribution': calculate_class_distribution(df),
        'correlation_matrix': calculate_correlation_matrix(df)
    }
