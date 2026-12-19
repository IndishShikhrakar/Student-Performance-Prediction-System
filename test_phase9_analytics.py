import os
import sys

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from app import app
from database.init_db import init_database

def run_tests():
    print("==================================================")
    print("   RUNNING PHASE 9 ANALYTICS & DASHBOARD TESTS    ")
    print("==================================================")

    init_database()
    client = app.test_client()

    # 1. Authenticate as Admin
    print("\n[Test 1] Authenticating Admin User...")
    resp = client.post('/login', data={'username': 'admin', 'password': 'admin123'}, follow_redirects=True)
    assert resp.status_code == 200, "Admin login failed!"

    # 2. GET /admin/analytics
    print("\n[Test 2] GET /admin/analytics (Comprehensive Analytics Report)...")
    resp_analytics = client.get('/admin/analytics')
    assert resp_analytics.status_code == 200, f"Analytics page failed: {resp_analytics.status_code}"
    
    html = resp_analytics.data.decode('utf-8')

    # Verify key sections
    assert "System Analytics & ML Evaluation Report" in html, "Report title missing!"
    assert "Descriptive Statistics of Main Academic Features" in html, "Descriptive stats table missing!"
    assert "Decision Tree Model Evaluation" in html, "Model evaluation section missing!"
    assert "Confusion Matrix" in html, "Confusion matrix section missing!"

    # Verify Chart.js Canvas IDs
    assert "classDistChart" in html, "Class Distribution Chart canvas missing!"
    assert "modelMetricsChart" in html, "Model Metrics Chart canvas missing!"
    assert "featureMeansChart" in html, "Feature Means Radar Chart canvas missing!"

    # Verify Test Dataset Disclaimer Label
    assert "20% held-out test dataset" in html, "Test dataset disclaimer label missing!"

    print("  [OK] Page rendered with 200 OK.")
    print("  [OK] All required student stats, descriptive stats, ML metrics, confusion matrix, & Chart.js canvases verified.")

    print("\n==================================================")
    print("   ALL PHASE 9 ANALYTICS TESTS PASSED 100%!       ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
