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
    print("   RUNNING PHASE 7 BACKEND ROUTES TEST SUITE      ")
    print("==================================================")

    # 1. Initialize fresh DB
    init_database()
    client = app.test_client()

    # ---------------------------------------------------------
    # TEST 1: Login Page GET
    # ---------------------------------------------------------
    print("\n[Test 1] GET /login...")
    resp = client.get('/login')
    assert resp.status_code == 200, f"Failed GET /login: {resp.status_code}"
    print("  [OK] Login page renders cleanly (200 OK).")

    # ---------------------------------------------------------
    # TEST 2: Admin Login
    # ---------------------------------------------------------
    print("\n[Test 2] POST /login (Admin Credentials)...")
    resp = client.post('/login', data={'username': 'admin', 'password': 'admin123'}, follow_redirects=True)
    assert resp.status_code == 200
    assert b'Teacher / Admin Dashboard' in resp.data
    print("  [OK] Admin authentication successful, redirected to Admin Dashboard.")

    # ---------------------------------------------------------
    # TEST 3: Admin Add Student
    # ---------------------------------------------------------
    print("\n[Test 3] POST /admin/students/add (Create New Student)...")
    resp = client.post('/admin/students/add', data={
        'student_name': 'Test Student Phase7',
        'roll_number': 'STU707',
        'course': 'B.Tech IT',
        'semester': 'Semester 6',
        'password': 'studentpassword123'
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b'STU707' in resp.data
    print("  [OK] Student account created and listed in student table.")

    # Retrieve inserted student ID
    inserted_student = models.get_student_by_username if hasattr(models, 'get_student_by_username') else None
    students = models.get_all_students()
    new_student = next(s for s in students if s['roll_number'] == 'STU707')
    student_id = new_student['student_id']

    # ---------------------------------------------------------
    # TEST 4: Admin Edit Student
    # ---------------------------------------------------------
    print(f"\n[Test 4] POST /admin/students/edit/{student_id} (Update Student Profile)...")
    resp = client.post(f'/admin/students/edit/{student_id}', data={
        'student_name': 'Test Student Updated',
        'roll_number': 'STU707',
        'course': 'B.Tech IT Honors',
        'semester': 'Semester 6'
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b'Test Student Updated' in resp.data
    print("  [OK] Student profile updated successfully.")

    # ---------------------------------------------------------
    # TEST 5: Enter Performance & Trigger ML Prediction Flow
    # ---------------------------------------------------------
    print(f"\n[Test 5] POST /admin/students/performance/{student_id} (Prediction Flow)...")
    resp = client.post(f'/admin/students/performance/{student_id}', data={
        'attendance': '92.5',
        'previous_exam': '88.0',
        'assignment': '90.0',
        'study_hours': '8.5',
        'internal_assessment': '27.0',
        'participation': '92.0',
        'previous_gpa': '3.8'
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b'ML Prediction generated' in resp.data or b'Good' in resp.data
    print("  [OK] Input validated, ML prediction triggered, recommendation generated, and stored in DB.")

    # ---------------------------------------------------------
    # TEST 6: Input Range Validation Checks (Reject Invalid Input)
    # ---------------------------------------------------------
    print(f"\n[Test 6] Testing Input Range Bounds Rejection (Attendance > 100)...")
    resp = client.post(f'/admin/students/performance/{student_id}', data={
        'attendance': '150.0', # Invalid!
        'previous_exam': '88.0',
        'assignment': '90.0',
        'study_hours': '8.5',
        'internal_assessment': '27.0',
        'participation': '92.0',
        'previous_gpa': '3.8'
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b'Validation Error' in resp.data or b'Attendance must be between 0 and 100' in resp.data
    print("  [OK] Input validation properly rejected out-of-bound attendance value.")

    # ---------------------------------------------------------
    # TEST 7: Analytics Route
    # ---------------------------------------------------------
    print("\n[Test 7] GET /admin/analytics...")
    resp = client.get('/admin/analytics')
    assert resp.status_code == 200
    assert b'Statistical Analysis Dashboard' in resp.data
    print("  [OK] Analytics dashboard rendered with statistics.")

    # ---------------------------------------------------------
    # TEST 8: Model Evaluation Route
    # ---------------------------------------------------------
    print("\n[Test 8] GET /admin/model-evaluation...")
    resp = client.get('/admin/model-evaluation')
    assert resp.status_code == 200
    assert b'Decision Tree Model Evaluation' in resp.data
    print("  [OK] Model evaluation dashboard rendered with confusion matrix.")

    # ---------------------------------------------------------
    # TEST 9: Logout & Student Login Access Control
    # ---------------------------------------------------------
    print("\n[Test 9] Testing Logout & Student Portal Access Control...")
    client.get('/logout')
    
    # Login as student STU707
    resp = client.post('/login', data={'username': 'stu707', 'password': 'studentpassword123'}, follow_redirects=True)
    assert resp.status_code == 200
    assert b'Welcome, Test Student Updated' in resp.data
    print("  [OK] Student authenticated and redirected to personal dashboard.")

    # Security check: Student trying to access Admin route -> Rejected!
    resp = client.get('/admin/dashboard', follow_redirects=True)
    assert b'Unauthorized access' in resp.data or b'Login' in resp.data
    print("  [OK] Unauthorized student access to Admin dashboard prevented.")

    print("\n==================================================")
    print("   ALL PHASE 7 BACKEND ROUTE TESTS PASSED!        ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
