import os
import sys
import unittest

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from app import app
import models
from database.init_db import init_database

def run_tests():
    print("==================================================")
    print("   RUNNING PHASE 8 FRONTEND & PAGES TEST SUITE    ")
    print("==================================================")

    init_database()
    client = app.test_client()

    # 1. Page 1: Login Page
    print("\n[Test 1] Page 1: Login Page (GET /login)...")
    resp = client.get('/login')
    assert resp.status_code == 200, f"Page 1 failed: {resp.status_code}"
    assert b'Welcome Back' in resp.data
    print("  [OK] Page 1 (Login) rendered cleanly with 200 OK.")

    # Authenticate as Admin
    client.post('/login', data={'username': 'admin', 'password': 'admin123'}, follow_redirects=True)

    # 2. Page 2: Admin Dashboard
    print("\n[Test 2] Page 2: Admin Dashboard (GET /admin/dashboard)...")
    resp = client.get('/admin/dashboard')
    assert resp.status_code == 200, f"Page 2 failed: {resp.status_code}"
    assert b'Teacher / Admin Dashboard' in resp.data
    print("  [OK] Page 2 (Admin Dashboard) rendered cleanly with 200 OK.")

    # 3. Page 3: Student List
    print("\n[Test 3] Page 3: Student List (GET /admin/students)...")
    resp = client.get('/admin/students')
    assert resp.status_code == 200, f"Page 3 failed: {resp.status_code}"
    assert b'Manage Students' in resp.data
    print("  [OK] Page 3 (Student List) rendered cleanly with 200 OK.")

    # 4. Page 4: Add Student
    print("\n[Test 4] Page 4: Add Student (GET & POST /admin/students/add)...")
    resp = client.get('/admin/students/add')
    assert resp.status_code == 200, f"Page 4 GET failed: {resp.status_code}"
    assert b'Add New Student' in resp.data
    
    resp_post = client.post('/admin/students/add', data={
        'student_name': 'Frontend Test Student',
        'roll_number': 'STU808',
        'course': 'B.Tech CS',
        'semester': 'Semester 5',
        'password': 'student123'
    }, follow_redirects=True)
    assert resp_post.status_code == 200
    assert b'STU808' in resp_post.data
    print("  [OK] Page 4 (Add Student) GET & POST verified.")

    # Retrieve student ID
    students = models.get_all_students()
    test_student = next(s for s in students if s['roll_number'] == 'STU808')
    sid = test_student['student_id']

    # 5. Page 5: Edit Student
    print(f"\n[Test 5] Page 5: Edit Student (GET & POST /admin/students/edit/{sid})...")
    resp = client.get(f'/admin/students/edit/{sid}')
    assert resp.status_code == 200, f"Page 5 GET failed: {resp.status_code}"
    assert b'Edit Student Profile' in resp.data

    resp_post = client.post(f'/admin/students/edit/{sid}', data={
        'student_name': 'Frontend Test Student Updated',
        'roll_number': 'STU808',
        'course': 'B.Tech CS Honors',
        'semester': 'Semester 5'
    }, follow_redirects=True)
    assert resp_post.status_code == 200
    assert b'Frontend Test Student Updated' in resp_post.data
    print("  [OK] Page 5 (Edit Student) GET & POST verified.")

    # 6. Page 6: Performance Input Form
    print(f"\n[Test 6] Page 6: Performance Input (GET /admin/students/performance/{sid})...")
    resp = client.get(f'/admin/students/performance/{sid}')
    assert resp.status_code == 200, f"Page 6 GET failed: {resp.status_code}"
    assert b'Academic Data & ML Prediction' in resp.data
    print("  [OK] Page 6 (Performance Input Form) rendered cleanly with 200 OK.")

    # 7. Page 7: Prediction Result Page
    print(f"\n[Test 7] Page 7: Prediction Result Display (POST /admin/students/performance/{sid})...")
    resp_pred = client.post(f'/admin/students/performance/{sid}', data={
        'attendance': '94.0',
        'previous_exam': '91.0',
        'assignment': '93.0',
        'study_hours': '8.5',
        'internal_assessment': '28.0',
        'participation': '95.0',
        'previous_gpa': '3.9'
    }, follow_redirects=False) # Check direct rendering of prediction_result.html
    assert resp_pred.status_code == 200, f"Page 7 failed: {resp_pred.status_code}"
    assert b'Prediction Result Details' in resp_pred.data
    assert b'Good Performance' in resp_pred.data or b'Model Confidence' in resp_pred.data
    assert b'Academic Recommendation' in resp_pred.data
    print("  [OK] Page 7 (Prediction Result) rendered cleanly with Student Name, Prediction, Confidence, & Recommendation.")

    # 8. Page 8: Student Dashboard
    print("\n[Test 8] Page 8: Student Dashboard (GET /student/dashboard)...")
    client.get('/logout')
    client.post('/login', data={'username': 'stu808', 'password': 'student123'}, follow_redirects=True)
    resp = client.get('/student/dashboard')
    assert resp.status_code == 200, f"Page 8 failed: {resp.status_code}"
    assert b'Academic Record' in resp.data or b'Welcome' in resp.data
    print("  [OK] Page 8 (Student Dashboard) rendered cleanly with 200 OK.")

    # 9. Page 9: Analytics & Model Evaluation
    print("\n[Test 9] Page 9: Analytics & Model Evaluation Pages...")
    client.get('/logout')
    client.post('/login', data={'username': 'admin', 'password': 'admin123'}, follow_redirects=True)
    
    resp_analytics = client.get('/admin/analytics')
    assert resp_analytics.status_code == 200, f"Analytics failed: {resp_analytics.status_code}"
    assert b'Statistical Analysis Dashboard' in resp_analytics.data

    resp_eval = client.get('/admin/model-evaluation')
    assert resp_eval.status_code == 200, f"Model Evaluation failed: {resp_eval.status_code}"
    assert b'Decision Tree Model Evaluation' in resp_eval.data
    print("  [OK] Page 9 (Analytics & Model Evaluation) rendered cleanly with 200 OK.")

    print("\n==================================================")
    print("   ALL 9 FRONTEND PAGES & LINKS PASSED 100%!     ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
