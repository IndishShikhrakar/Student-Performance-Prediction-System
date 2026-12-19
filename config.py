import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'ai-student-performance-prediction-secret-key-2026'
    DATABASE_PATH = os.path.join(BASE_DIR, 'database', 'student_performance.db')
    SCHEMA_PATH = os.path.join(BASE_DIR, 'database', 'schema.sql')
    DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'student_data.csv')
    MODEL_PATH = os.path.join(BASE_DIR, 'model', 'decision_tree.joblib')
    SCALER_PATH = os.path.join(BASE_DIR, 'model', 'scaler.joblib')
    METRICS_PATH = os.path.join(BASE_DIR, 'model', 'metrics.json')
